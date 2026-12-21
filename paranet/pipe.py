import dataclasses
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from mpi4py import MPI

from paranet.dataset import Dataset
from paranet.layers import MLP


class PipeInstr:
    pass


@dataclass
class ZeroGrad(PipeInstr):
    """
    Set param.grad to zero for all trainable parameters in model
    This starts a new phase of gradient accumulation
    """

    pass


@dataclass
class OptimizerStep(PipeInstr):
    """
    Update the trainable parameters of the model using parameter.grad
    """

    pass


@dataclass
class BufferPipeInstr(PipeInstr):
    buffer_id: int


@dataclass
class RecvActivations(BufferPipeInstr):
    """
    Recv activations from the previous pipeline stage and store them into
    a buffer. Currently, this is a blocking Op.
    """

    pass


@dataclass
class SendActivations(BufferPipeInstr):
    """
    Send the results of the local FWD-pass to the next pipeline stage
    Currently, this is a blocking Op.
    """

    pass


@dataclass
class RecvOutputGrad(BufferPipeInstr):
    """
    Recv gradients wrt the outputs of the local FWD-pass from the next pipeline stage
    and store them into a buffer. Currently, this is a blocking Op.
    """

    pass


@dataclass
class SendInputGrad(BufferPipeInstr):
    """
    Send gradients wrt the inputs of the local FWD-pass to the previous pipeline stage
    and store them into a buffer. Currently, this is a blocking Op.
    """

    pass


@dataclass
class MuBatchPipeInstr(PipeInstr):
    buffer_id: int
    mubatch_id: int


@dataclass
class Forward(MuBatchPipeInstr):
    """
    Perform a local FWD-pass on the given `mubatch_id`-μBatch and store the
    result in the given buffer.
    """

    pass


@dataclass
class BackwardGradAcc(MuBatchPipeInstr):
    """
    Perform a local BWD-pass on the given `mubatch_id`-μBatch and store the
    result in the given buffer. Accumulate the gradients for each parameter
    in param.grad (ie param.grad += <grad of μBatch wrt param>).
    """

    pass


@dataclass
class BackwardGradAllReduce(MuBatchPipeInstr):
    """
    Like `BackwardGradAcc`, but start non-blocking AllReduce for each param.grad
    once it has been computed. This interleaves communication & computation while
    performing the local BWDs pass.
    """

    pass


@dataclass
class LoadInstruction(MuBatchPipeInstr):
    pass


@dataclass
class LoadMuBatchInput(LoadInstruction):
    """
    Load the inputs X of a new μBatch into the given buffer.
    """

    pass


@dataclass
class LoadMuBatchTarget(LoadInstruction):
    """
    Load the targets y of a new μBatch into the given buffer.
    """

    pass


class Schedule(ABC):
    def __init__(self, num_micro_batches, num_stages, stage_id):
        assert stage_id < num_stages
        self.num_stages = num_stages
        self.stage_id = stage_id
        self.num_micro_batches = num_micro_batches

    @abstractmethod
    def steps(self):
        """
        This returns a generator, which contains all the operations to
        process a single batch
        """
        pass

    @property
    @abstractmethod
    def num_buffers(self):
        """
        The number of buffers necessary for sending & receiving data.
        This should always be a multiple of 2, since we have input buffers and
        corresponding output buffers (at least during training)
        """
        pass

    @property
    def is_first_stage(self):
        return self.stage_id == 0

    @property
    def is_last_stage(self):
        return self.stage_id == self.num_stages - 1

    def is_first_mubatch(self, mubatch_id):
        return mubatch_id == 0

    def is_last_mubatch(self, mubatch_id):
        return mubatch_id == self.num_micro_batches - 1

    def is_valid_stage_id(self, stage_id):
        return 0 <= stage_id < self.num_stages


class NaiveParallelSchedule(Schedule):
    """
    A pipeline schedule without any interleaving of μBatches.
    Only one pipeline stage is activate at any given time
    """

    def steps(self):
        yield [ZeroGrad()]
        for mubatch_id in range(self.num_micro_batches):
            yield self.steps_mubatch(mubatch_id)
        # updating the weights is the last step of processing a batch
        yield [OptimizerStep()]

    def steps_mubatch(self, mubatch_id):
        cmds = []
        if self.is_first_stage:
            cmds.append(LoadMuBatchInput(mubatch_id=mubatch_id, buffer_id=0))
        else:
            cmds.append((RecvActivations(buffer_id=0)))
        cmds.append(Forward(buffer_id=0, mubatch_id=mubatch_id))
        if self.is_last_stage:
            cmds.append(LoadMuBatchTarget(mubatch_id=mubatch_id, buffer_id=0))
        else:
            cmds.append(SendActivations(buffer_id=0))
            cmds.append(RecvOutputGrad(buffer_id=0))
        if self.is_last_mubatch(mubatch_id):
            cmds.append(BackwardGradAllReduce(buffer_id=0, mubatch_id=mubatch_id))
        else:
            cmds.append(BackwardGradAcc(buffer_id=0, mubatch_id=mubatch_id))
        if not self.is_first_stage:
            cmds.append(SendInputGrad(buffer_id=0))
        return cmds

    @property
    def num_buffers(self):
        # need 1 Buffer for receiving input and 1 buffer for sending output
        # since this is naive PP, there's only ever one μB in flight at the
        # same time
        return 2


class GPipeSchedule(Schedule):
    def steps(self):
        yield [ZeroGrad()]

        # STAGE 1: FWD all μBatches
        for mubatch_id in range(self.num_micro_batches):
            yield self.steps_FWD_mubatch(mubatch_id)

        # STAGE 2: BWD all μBatches
        for mubatch_id in reversed(range(self.num_micro_batches)):
            yield from self.steps_BWD_mubatch(mubatch_id)

        # updating the weights is the last step of processing any batch
        yield [OptimizerStep()]

    def steps_BWD_mubatch(self, mubatch_id):
        cmds = []
        if self.is_last_stage:
            cmds.append(LoadMuBatchTarget(mubatch_id=mubatch_id, buffer_id=0))
        else:
            cmds.append(RecvOutputGrad(buffer_id=0))
        if self.is_first_mubatch(mubatch_id):
            # interleaved backprop & AllReduce during last μBatch of BWD
            cmds.append(BackwardGradAllReduce(buffer_id=0, mubatch_id=mubatch_id))
        else:
            cmds.append(BackwardGradAcc(buffer_id=0, mubatch_id=mubatch_id))
        if not self.is_first_stage:
            cmds.append(SendInputGrad(buffer_id=0))
        yield cmds

    def steps_FWD_mubatch(self, mubatch_id):
        cmds = []
        if self.is_first_stage:
            cmds.append(LoadMuBatchInput(buffer_id=0, mubatch_id=mubatch_id))
        else:
            cmds.append(RecvActivations(buffer_id=0))
        cmds.append(Forward(buffer_id=0, mubatch_id=mubatch_id))
        # the last stage just discards the output of its `forward()` pass since
        # it's not necessary for running BWD. The last stage just needs the target values
        # (loaded from disk) and the activations (cached inside the `Module`s) for BWD.
        if not self.is_last_stage:
            cmds.append(SendActivations(buffer_id=0))
        return cmds

    @property
    def num_buffers(self):
        # TODO should keep more buffers around and make the sending & receiving async
        return 2


class InferenceSchedule(Schedule):
    def steps(self):
        for mubatch_id in range(self.num_micro_batches):
            cmds = []

            if self.is_first_stage:
                cmds.append(LoadMuBatchInput(mubatch_id=mubatch_id, buffer_id=0))
            else:
                cmds.append(RecvActivations(buffer_id=0))

            cmds.append(Forward(buffer_id=0, mubatch_id=mubatch_id))

            if not self.is_last_stage:
                cmds.append(SendActivations(buffer_id=0))
            yield cmds

    @property
    def num_buffers(self):
        # Could be done with 1 buffer (by doing the FWD inplace)
        return 2


class PipeDreamSchedule:
    def __init__(self):
        raise NotImplementedError()


def backprop_allreduce_gradient(comm, param):
    """
    start a non-blocking AllReduce for the parameters for which we just
    calculated the final gradient.
    This interleaves communication of this layer's gradients with
    computation of the next layers gradients

    Starting a new communication for each parameter is quite wasteful, particularly if
    the parameters are small. PyTorch's DDP implementation uses bucketing to get around this.
    """
    if not param.requires_grad:
        param._request = None
        return
    if comm is None or comm.Get_size() <= 1:
        param._request = None
        return
    # we won't be touching param.grad until the Op is done, so we do it inplace
    param._request = comm.Iallreduce(
        sendbuf=MPI.IN_PLACE, recvbuf=param.grad, op=MPI.SUM
    )


def backprop_block_and_ep_allreduce(ep_comm, params):
    """
    Wait for the DP-axis Iallreduces, then run an EP-axis allreduce for every
    parameter that isn't tagged `_skip_ep_allreduce`.

    Tagged params (router + experts inside MoE) are excluded: experts are
    sharded across EP and the router is allreduced internally inside
    `MoE._backward_ep` already.

    Doing DP first then EP serially avoids two simultaneous in-place collectives
    on the same `param.grad` buffer. The EP pass is itself pipelined with
    Iallreduce + Waitall so per-param latency at least overlaps.
    """
    requests = [
        param._request
        for param in params
        if param.requires_grad and getattr(param, "_request", None) is not None
    ]
    if requests:
        MPI.Request.Waitall(requests)

    if ep_comm is None or ep_comm.Get_size() <= 1:
        return
    ep_requests = []
    for param in params:
        if not param.requires_grad:
            continue
        if getattr(param, "_skip_ep_allreduce", False):
            continue
        ep_requests.append(
            ep_comm.Iallreduce(MPI.IN_PLACE, param.grad, op=MPI.SUM)
        )
    if ep_requests:
        MPI.Request.Waitall(ep_requests)


class Worker:
    """
    Executes all stages in a schedule, during each batch
    The buffers don't keep any state between batches.
    """

    input_buffers = None
    output_buffers = None

    def __init__(
        self,
        dp_comm: MPI.Comm,
        pp_comm: MPI.Comm,
        model: MLP,
        dataset: Dataset,
        optimizer,
        ep_comm: MPI.Comm = None,
    ):
        self.stage_id = pp_comm.Get_rank()
        self.pipeline_depth = pp_comm.Get_size()
        self.dp_comm = dp_comm
        self.pp_comm = pp_comm
        self.ep_comm = ep_comm
        self.model = model
        self.dataset = dataset
        self.optimizer = optimizer
        # Used for diagnostics in execute()'s exception handler
        self.dp_rank = dp_comm.Get_rank() if dp_comm is not None else 0
        self.ep_rank = ep_comm.Get_rank() if ep_comm is not None else 0

    def load_micro_batch_input(self, batch_id, mubatch_id, buffer_id):
        data = self.dataset.load_micro_batch_input(batch_id, mubatch_id)
        assert (
            data.shape == self.input_buffers[buffer_id].shape
        ), f"shape is {data.shape} but should be {self.input_buffers[buffer_id].shape}"
        self.input_buffers[buffer_id] = data

    def load_micro_batch_target(self, batch_id, mubatch_id, buffer_id):
        data = self.dataset.load_micro_batch_target(batch_id, mubatch_id)
        assert self.output_buffers[buffer_id].shape == data.shape
        self.output_buffers[buffer_id] = data

    def send_activations(self, buffer_id):
        self.pp_comm.Send(self.output_buffers[buffer_id], self.get_successor())

    def recv_activations(self, buffer_id, **kwargs):
        """Receive activations from the previous stage."""
        self.pp_comm.Recv(self.input_buffers[buffer_id], self.get_predecessor())

    def send_grad(self, buffer_id):
        # send backwards
        self.pp_comm.Send(self.input_buffers[buffer_id], self.get_predecessor())

    def recv_grad(self, buffer_id):
        # receive from next
        self.pp_comm.Recv(self.output_buffers[buffer_id], self.get_successor())

    def forward(self, buffer_id, mubatch_id):
        # FWD pass transforms input buffer into output buffer
        self.output_buffers[buffer_id] = self.model.forward(
            inputs=self.input_buffers[buffer_id], mubatch_id=mubatch_id
        )

    def backward_and_reduce(self, buffer_id, mubatch_id):
        # hooks for AllReducing-ing the gradient across all dp_workers, then
        # over the EP axis for any parameter not tagged _skip_ep_allreduce.
        self.model.register_grad_hook(
            lambda param: backprop_allreduce_gradient(self.dp_comm, param)
        )
        ep_comm = self.ep_comm
        self.model.register_post_grad_hook(
            lambda params: backprop_block_and_ep_allreduce(ep_comm, params)
        )

        # regular backwards pass will trigger the AR hooks
        self.backward_accumulate(buffer_id, mubatch_id=mubatch_id)

        self.model.reset_grad_hooks()
        self.model.reset_post_grad_hooks()

    def backward_accumulate(self, buffer_id, mubatch_id):
        # BWD pass transforms output buffer into input buffer
        self.input_buffers[buffer_id] = self.model.backward(
            dout=self.output_buffers[buffer_id], mubatch_id=mubatch_id
        )

    def optimizer_step(self):
        self.optimizer.step()

    def zero_grad(self):
        self.model.zero_grad()

    def get_predecessor(self):
        return self.stage_id - 1

    def get_successor(self):
        return self.stage_id + 1

    _INSTRUCTION_MAP = {
        LoadMuBatchInput: load_micro_batch_input,
        LoadMuBatchTarget: load_micro_batch_target,
        Forward: forward,
        BackwardGradAllReduce: backward_and_reduce,
        BackwardGradAcc: backward_accumulate,
        OptimizerStep: optimizer_step,
        ZeroGrad: zero_grad,
        RecvActivations: recv_activations,
        SendActivations: send_activations,
        RecvOutputGrad: recv_grad,
        SendInputGrad: send_grad,
    }

    def execute(self, sched, batch_id):
        """
        Setup buffers and use the configured schedule to execute a full batch.
        """
        assert sched.num_buffers % 2 == 0

        input_dim = self.model.in_dim
        output_dim = self.model.out_dim
        mubatch_size = self.dataset.mubatch_size

        self.input_buffers = [
            np.zeros((mubatch_size, input_dim), dtype=np.float32)
            for _ in range(sched.num_buffers // 2)
        ]
        self.output_buffers = [
            np.zeros((mubatch_size, output_dim), dtype=np.float32)
            for _ in range(sched.num_buffers // 2)
        ]

        self.pp_comm.Barrier()

        try:
            for commands in sched.steps():
                for command in commands:
                    if isinstance(command, LoadInstruction):
                        # data loaders need the current batch_id; nothing else does
                        self._INSTRUCTION_MAP[type(command)](
                            self, batch_id, **dataclasses.asdict(command)
                        )
                    else:
                        self._INSTRUCTION_MAP[type(command)](
                            self, **dataclasses.asdict(command)
                        )
        except Exception as e:
            print(
                f"Error in worker stage={self.stage_id} dp={self.dp_rank} "
                f"ep={self.ep_rank}: {e}"
            )
            import traceback
            traceback.print_exc()
            self.pp_comm.Abort()