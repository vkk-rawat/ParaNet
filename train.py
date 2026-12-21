import argparse
import time
import threading
from pathlib import Path

import numpy as np
from mpi4py import MPI

from paranet.dataset import Dataset
from paranet.layers import MLP, MoE, Linear, Sequential, Softmax, MSELoss
from paranet.optimizer import SGD
from paranet.pipe import (
    GPipeSchedule,
    InferenceSchedule,
    NaiveParallelSchedule,
    PipeDreamSchedule,
    Worker,
)
from paranet.utils import assert_sync, get_model_hash, make_comms
# Import visualization server components
try:
    from paranet.server import (
        start_monitoring_server,
        update_training_state,
        register_process,
        update_metrics,
        mark_training_complete
    )
    VISUALIZATION_ENABLED = True
except ImportError:
    VISUALIZATION_ENABLED = False
    print("Visualization server not available. Run without monitoring.")


def compute_accuracy(model, worker, dataset):
    """
    Compute accuracy using a safer approach
    """
    model.eval()

    try:
        correct = 0
        total = 0
        
        # Make sure processes are synchronized 
        if worker.pp_comm is not None:
            worker.pp_comm.Barrier()
        
        compute_start = time.time()
        
        for batch_id in range(dataset.get_num_batches()):
            schedule = InferenceSchedule(
                num_micro_batches=1,
                num_stages=worker.pipeline_depth,
                stage_id=worker.stage_id,
            )
            
            worker.execute(schedule, batch_id)
            
            # Synchronize after each batch
            if worker.pp_comm is not None:
                worker.pp_comm.Barrier()

            if worker.stage_id == worker.pipeline_depth - 1:
                pred = np.argmax(worker.output_buffers[0], axis=-1)
                target = np.argmax(dataset.load_micro_batch_target(batch_id, 0), axis=-1)
                correct += np.sum(pred == target)
                total += pred.shape[0]
        
        compute_time = time.time() - compute_start
        model.train()
        
        # One final barrier to ensure all processes are done
        if worker.pp_comm is not None:
            worker.pp_comm.Barrier()
            
        if worker.stage_id == worker.pipeline_depth - 1:
            accuracy = correct / total
            return accuracy, compute_time
        return None, compute_time
    except Exception as e:
        print(f"Error computing accuracy: {str(e)}")
        if worker.pp_comm is not None:
            worker.pp_comm.Abort()
        return None, 0


SCHEDULE_NAME_TO_CLS = {
    "naive": NaiveParallelSchedule,
    "gpipe": GPipeSchedule,
    "pipedream": PipeDreamSchedule,
}

EPOCHS = 20
# We use a big batch size, to make training more amenable to parallelization
GLOBAL_BATCH_SIZE = 128
N_MUBATCHES = 4


# ----------------------------------------------------------------------
# DP+EP training path (PP=1).  Bypasses the Worker/schedule machinery —
# with PP=1 there is no pipeline to schedule, so we run forward/backward
# directly and synchronise gradients via dp_comm + ep_comm.
# ----------------------------------------------------------------------
def build_moe_model(global_batch_size, n_experts, top_k, ep_comm):
    """A 3-layer MNIST classifier with one MoE block in the middle (PP=1)."""
    layers = [
        Linear(784, 128, activation="relu"),
        MoE(
            in_dims=128,
            hidden_dims=64,
            out_dims=128,
            n_experts=n_experts,
            top_k=top_k,
            capacity_factor=1.25,
            aux_loss_coef=0.01,
            ep_comm=ep_comm,
        ),
        Linear(128, 10, activation=None),
        Softmax(),
        MSELoss(batch_size=global_batch_size),
    ]
    model = Sequential(layers)
    model.in_dim, model.out_dim = 784, 10
    return model


def build_moe_mlp_pp(stage_idx, n_stages, global_batch_size, n_experts, top_k, ep_comm):
    """
    PP-aware MoE-MLP. Each stage owns a contiguous slice of the network:
      stage 0: Linear(784→128, relu), MoE(128, 64, 128)
      stage 1: Linear(128→10), Softmax, MSELoss

    The MoE block lives on stage 0 in this schema; the heavy alltoall comm
    happens during stage 0's forward/backward, transparent to the schedule.
    """
    if n_stages == 1:
        return build_moe_model(global_batch_size, n_experts, top_k, ep_comm)
    if n_stages != 2:
        raise NotImplementedError(
            f"build_moe_mlp_pp only supports PP=1 or PP=2 (got {n_stages})"
        )
    if stage_idx == 0:
        layers = [
            Linear(784, 128, activation="relu"),
            MoE(
                in_dims=128, hidden_dims=64, out_dims=128,
                n_experts=n_experts, top_k=top_k,
                capacity_factor=1.25, aux_loss_coef=0.01,
                ep_comm=ep_comm,
            ),
        ]
        in_dim, out_dim = 784, 128
    else:
        layers = [
            Linear(128, 10, activation=None),
            Softmax(),
            MSELoss(batch_size=global_batch_size),
        ]
        in_dim, out_dim = 128, 10
    model = Sequential(layers)
    model.in_dim, model.out_dim = in_dim, out_dim
    return model


def sync_gradients(model, dp_comm, ep_comm):
    """
    Allreduce parameter gradients across DP and (where applicable) EP.

    `_skip_ep_allreduce` parameters (set on every MoE-owned param) are excluded
    from the EP pass: experts are sharded so different EP ranks own different
    params; the router is already EP-synced inside MoE._backward_ep. Everything
    else (the surrounding dense Linears) is replicated across both axes and
    needs both reductions.
    """
    do_dp = dp_comm is not None and dp_comm.Get_size() > 1
    do_ep = ep_comm is not None and ep_comm.Get_size() > 1
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if do_ep and not getattr(p, "_skip_ep_allreduce", False):
            ep_comm.Allreduce(MPI.IN_PLACE, p.grad, op=MPI.SUM)
        if do_dp:
            dp_comm.Allreduce(MPI.IN_PLACE, p.grad, op=MPI.SUM)


def evaluate_moe(model, val_dataset, dp_comm, ep_comm, world_comm):
    """Run forward on the validation set and gather accuracy on rank 0."""
    model.eval()
    correct_local = 0
    total_local = 0
    for batch_id in range(val_dataset.get_num_batches()):
        for mu in range(val_dataset.get_num_mubatches()):
            X = val_dataset.load_micro_batch_input(batch_id, mu)
            y = val_dataset.load_micro_batch_target(batch_id, mu)
            out = model.forward(X, mubatch_id=0)
            pred = np.argmax(out, axis=-1)
            tgt  = np.argmax(y,   axis=-1)
            correct_local += int(np.sum(pred == tgt))
            total_local   += pred.shape[0]
    model.train()
    correct = world_comm.allreduce(correct_local, op=MPI.SUM)
    total   = world_comm.allreduce(total_local,   op=MPI.SUM)
    return correct / max(total, 1)


def train_moe(args):
    """Self-contained DP+EP training loop. Requires args.pp == 1."""
    assert args.pp == 1, "MoE+PP composition is milestone 3 (not yet wired)"
    world = MPI.COMM_WORLD
    DP, PP, EP = args.dp, args.pp, args.ep
    assert DP * PP * EP == world.Get_size(), (
        f"world={world.Get_size()} but DP*PP*EP={DP*PP*EP}"
    )

    dp_comm, pp_comm, ep_comm, (dp_idx, pp_idx, ep_idx) = make_comms(DP, PP, EP)

    # Data is sharded across the (DP, EP) plane: every (dp_idx, ep_idx) cell
    # gets its own slice of the global batch.
    data_size = DP * EP
    data_rank = dp_idx * EP + ep_idx
    assert GLOBAL_BATCH_SIZE % data_size == 0, (
        f"global_batch={GLOBAL_BATCH_SIZE} must divide DP*EP={data_size}"
    )
    local_bs = GLOBAL_BATCH_SIZE // data_size

    save_dir = Path("data/mnist_784/")
    train_ds = Dataset(save_dir, GLOBAL_BATCH_SIZE, local_bs, validation=False)
    train_ds.load(data_rank, data_size)
    val_ds = Dataset(save_dir, GLOBAL_BATCH_SIZE, local_bs, validation=True)
    val_ds.load(data_rank, data_size)

    model = build_moe_model(GLOBAL_BATCH_SIZE, args.n_experts, args.top_k, ep_comm)
    model.train()
    optimizer = SGD(model.parameters(), lr=args.lr)

    if world.Get_rank() == 0:
        print(f"[moe] world={world.Get_size()} DP={DP} PP={PP} EP={EP}")
        print(f"[moe] n_experts={args.n_experts} top_k={args.top_k} "
              f"local_bs={local_bs} epochs={args.epochs}")
        print(f"[moe] model: {model.layers}")

    start = time.time()
    for epoch in range(args.epochs):
        # Eval before the epoch
        acc = evaluate_moe(model, val_ds, dp_comm, ep_comm, world)
        if world.Get_rank() == 0:
            print(f"[moe] epoch={epoch} val_acc={acc*100:.2f}% "
                  f"elapsed={time.time()-start:.1f}s")

        epoch_loss_sum = 0.0
        epoch_steps = 0
        for batch_id in range(train_ds.get_num_batches()):
            for mu in range(train_ds.get_num_mubatches()):
                X = train_ds.load_micro_batch_input(batch_id, mu)
                y = train_ds.load_micro_batch_target(batch_id, mu)
                model.zero_grad()
                out = model.forward(X, mubatch_id=0)
                # Track an MSE-style loss (average per-example) for logging
                loss_local = float(((out - y) ** 2).sum() / GLOBAL_BATCH_SIZE)
                epoch_loss_sum += loss_local
                epoch_steps += 1
                # Backward through the Sequential — MSELoss.backward consumes
                # `y` and produces the actual gradient
                model.backward(y, mubatch_id=0)
                sync_gradients(model, dp_comm, ep_comm)
                optimizer.step()

        # epoch_loss_sum is a per-rank partial sum (each rank saw 1/data_size
        # of the data each step); average across all data-parallel ranks.
        global_loss_sum = world.allreduce(epoch_loss_sum, op=MPI.SUM)
        global_steps    = world.allreduce(epoch_steps,    op=MPI.SUM)
        if world.Get_rank() == 0:
            print(f"[moe] epoch={epoch} mean_loss={global_loss_sum/global_steps:.4f}")

    # Final eval
    acc = evaluate_moe(model, val_ds, dp_comm, ep_comm, world)
    if world.Get_rank() == 0:
        print(f"[moe] DONE epochs={args.epochs} final_val_acc={acc*100:.2f}% "
              f"total={time.time()-start:.1f}s")

    # Sanity: replicated layers must agree across DP. Also true across EP for
    # non-MoE layers, but not inside the MoE.
    assert_sync(dp_comm, get_model_hash(model))


def train_moe_with_pp(args):
    """
    DP+PP+EP training using the Worker/schedule machinery.

    The MoE's alltoall happens internally inside model.forward/backward during
    a `Forward`/`BackwardGradAcc` pipeline instruction — the schedule itself
    is unmodified. The DP + EP gradient sync is handled by the
    `backprop_block_and_ep_allreduce` post-grad hook installed by Worker.
    """
    world = MPI.COMM_WORLD
    DP, PP, EP = args.dp, args.pp, args.ep
    assert DP * PP * EP == world.Get_size(), (
        f"world={world.Get_size()} but DP*PP*EP={DP*PP*EP}"
    )

    dp_comm, pp_comm, ep_comm, (dp_idx, pp_idx, ep_idx) = make_comms(DP, PP, EP)
    is_leader = (pp_idx == PP - 1) and (dp_idx == 0) and (ep_idx == 0)

    # Data sharding across the (DP, EP) plane. PP stages within a (dp, ep)
    # cell share the same data slice (only stage 0 reads input, only stage
    # N-1 reads target — but every stage loads the slice; small overhead).
    data_size = DP * EP
    data_rank = dp_idx * EP + ep_idx
    assert GLOBAL_BATCH_SIZE % data_size == 0, (
        f"global_batch={GLOBAL_BATCH_SIZE} must divide DP*EP={data_size}"
    )
    local_bs = GLOBAL_BATCH_SIZE // data_size
    assert local_bs % N_MUBATCHES == 0, (
        f"local_bs={local_bs} must divide N_MUBATCHES={N_MUBATCHES}"
    )

    save_dir = Path("data/mnist_784/")
    train_ds = Dataset(save_dir, GLOBAL_BATCH_SIZE,
                       mubatch_size=local_bs // N_MUBATCHES, validation=False)
    train_ds.load(data_rank, data_size)
    val_ds = Dataset(save_dir, GLOBAL_BATCH_SIZE,
                     mubatch_size=GLOBAL_BATCH_SIZE, validation=True)
    val_ds.load(0, 1)  # full val set on every rank, one mubatch == one batch

    model = build_moe_mlp_pp(
        pp_idx, PP, GLOBAL_BATCH_SIZE, args.n_experts, args.top_k, ep_comm,
    )
    model.train()
    optimizer = SGD(model.parameters(), lr=args.lr)

    worker = Worker(dp_comm, pp_comm, model, train_ds, optimizer, ep_comm=ep_comm)
    val_worker = Worker(None, pp_comm, model, val_ds, None, ep_comm=ep_comm)

    if world.Get_rank() == 0:
        print(f"[moe-pp] world={world.Get_size()} DP={DP} PP={PP} EP={EP}")
        print(f"[moe-pp] n_experts={args.n_experts} top_k={args.top_k} "
              f"local_bs={local_bs} mubatch={local_bs // N_MUBATCHES} "
              f"epochs={args.epochs} schedule={args.schedule}")

    sched_cls = SCHEDULE_NAME_TO_CLS[args.schedule]
    start = time.time()

    for epoch in range(args.epochs):
        # Validation pass via the InferenceSchedule (every rank participates;
        # only the chosen leader prints). compute_accuracy returns (acc, time)
        # only on the last PP stage; on others it returns (None, _).
        acc, _ = compute_accuracy(model, val_worker, val_ds)
        if is_leader and acc is not None:
            print(f"[moe-pp] epoch={epoch} val_acc={acc*100:.2f}% "
                  f"elapsed={time.time()-start:.1f}s")

        for batch_id in range(train_ds.get_num_batches()):
            sched = sched_cls(
                num_micro_batches=N_MUBATCHES,
                num_stages=PP,
                stage_id=pp_idx,
            )
            worker.execute(sched, batch_id)

    acc, _ = compute_accuracy(model, val_worker, val_ds)
    if is_leader and acc is not None:
        print(f"[moe-pp] DONE epochs={args.epochs} final_val_acc={acc*100:.2f}% "
              f"total={time.time()-start:.1f}s")

    # Replicated layers must agree across DP after training.
    assert_sync(dp_comm, get_model_hash(model))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dp",
        type=int,
        default=1,
        help="Degree of data parallelism (=number of full model replicas)",
    )
    parser.add_argument("--pp", type=int, default=1, help="Number of pipeline stages")
    parser.add_argument(
        "--schedule", type=str, choices=["pipedream", "gpipe", "naive"], default="naive"
    )
    parser.add_argument(
        "--visualize", action="store_true", help="Enable visualization server"
    )
    parser.add_argument(
        "--port", type=int, default=5000, help="Port for visualization server"
    )
    parser.add_argument(
        "--ep", type=int, default=1,
        help="Degree of expert parallelism (sharded across ep_comm)",
    )
    parser.add_argument(
        "--n-experts", type=int, default=4,
        help="Number of experts in the MoE block (must divide --ep)",
    )
    parser.add_argument(
        "--top-k", type=int, default=2,
        help="Number of experts each token is routed to",
    )
    parser.add_argument(
        "--epochs", type=int, default=EPOCHS, help="Training epochs",
    )
    parser.add_argument(
        "--lr", type=float, default=0.006, help="Learning rate",
    )
    args = parser.parse_args()

    # MoE branches.  PP=1 uses the lightweight direct loop; PP>1 goes through
    # the schedule/Worker machinery and benefits from microbatching.
    if args.ep > 1:
        if args.pp == 1:
            train_moe(args)
        else:
            train_moe_with_pp(args)
        import sys
        sys.exit(0)
    DP_tile_factor = args.dp
    PP_tile_factor = args.pp

    assert DP_tile_factor >= 1 and PP_tile_factor >= 1
    assert DP_tile_factor * PP_tile_factor == MPI.COMM_WORLD.size, (
        f"Number of started workers is {MPI.COMM_WORLD.size}, "
        f"but should be {DP_tile_factor * PP_tile_factor} (DP * PP)"
    )
    assert (
        GLOBAL_BATCH_SIZE % DP_tile_factor == 0
    ), "Batch size must be properly divisible by DP"

    # create MPI communicators for data parallel AllReduce & pipeline parallel send & recv
    # if the `color=` parameter is the same, then those two workers end up in the same communicator
    dp_comm = MPI.COMM_WORLD.Split(color=MPI.COMM_WORLD.Get_rank() % PP_tile_factor)
    # to run it truly distributed (like on a RaspberryPi cluster) you'd use comm.Split_type
    # instead of this color splitting, eg TYPE_SOCKET for PP
    pp_comm = MPI.COMM_WORLD.Split(color=MPI.COMM_WORLD.Get_rank() // PP_tile_factor)
    # sanity check
    assert dp_comm.Get_size() == DP_tile_factor and pp_comm.Get_size() == PP_tile_factor

    # Set up the local model.
    # Layer_sizes is the total model size, which we split into PP-many stages
    layer_sizes = [784, 128, 127, 126, 125, 124, 123, 10]
    model = MLP(
        layer_sizes,
        stage_idx=pp_comm.rank,
        n_stages=PP_tile_factor,
        batch_size=GLOBAL_BATCH_SIZE,
    )
    model.train()

    optimizer = SGD(model.parameters(), lr=0.006)

    # Initialize visualization server (only on rank 0)
    if VISUALIZATION_ENABLED and args.visualize and MPI.COMM_WORLD.Get_rank() == 0:
        server_thread = threading.Thread(
            target=start_monitoring_server,
            args=(args.port,),
            daemon=True
        )
        server_thread.start()
        print(f"Visualization server started at http://localhost:{args.port}")
        
    # Register this process with the visualization system
    if VISUALIZATION_ENABLED and args.visualize:
        # Get a string representation of model layers
        model_layers_str = str(model).replace('\n', ' ')
        
        # Register this process
        register_process(
            rank=MPI.COMM_WORLD.Get_rank(),
            world_size=MPI.COMM_WORLD.Get_size(),
            stage_id=pp_comm.rank,
            dp_rank=dp_comm.rank,
            layers=model_layers_str
        )
        
        # Set initial training state
        if MPI.COMM_WORLD.Get_rank() == 0:
            update_training_state(epoch=0, iteration=0, status='initializing')

    # Each DP-worker gets a slice of the global batch-size
    # TODO not every worker needs the dataset
    save_dir = Path("data/mnist_784/")
    local_batch_size = GLOBAL_BATCH_SIZE // DP_tile_factor
    dataset = Dataset(
        save_dir,
        global_batch_size=GLOBAL_BATCH_SIZE,
        mubatch_size=local_batch_size // N_MUBATCHES,
        validation=False,
    )
    dataset.load(dp_comm.Get_rank(), dp_comm.Get_size())
    worker = Worker(dp_comm, pp_comm, model, dataset, optimizer)

    val_dataset = Dataset(
        save_dir,
        global_batch_size=GLOBAL_BATCH_SIZE,
        mubatch_size=GLOBAL_BATCH_SIZE,
        validation=True,
    )
    val_dataset.load(DP_rank=0, DP_size=1)
    val_worker = Worker(None, pp_comm, model, val_dataset, None)

    # Update status to running
    if VISUALIZATION_ENABLED and args.visualize and MPI.COMM_WORLD.Get_rank() == 0:
        update_training_state(epoch=0, iteration=0, status='running')

    # Track metrics
    total_compute_time = 0
    total_comm_time = 0
    current_loss = 0

    start_time = time.time()
    for iteration in range(EPOCHS):
        epoch_start_time = time.time()
        
        # Compute and report accuracy
        accuracy_result, accuracy_compute_time = compute_accuracy(model, val_worker, val_dataset)
        
        if accuracy_result is not None:
            accuracy = accuracy_result * 100  # Convert to percentage
            print(
                f"Epoch: {iteration}, Time Spent: {time.time() - start_time:.2f}s, Accuracy: {accuracy:.2f}%",
            )
            
            # Report metrics to visualization server
            if VISUALIZATION_ENABLED and args.visualize:
                update_metrics(
                    rank=MPI.COMM_WORLD.Get_rank(),
                    metrics_dict={
                        'accuracy': accuracy,
                        'loss': current_loss,
                        'throughput': GLOBAL_BATCH_SIZE / (time.time() - epoch_start_time + 1e-6),
                        'compute_time': total_compute_time,
                        'comm_time': total_comm_time,
                        'utilization': total_compute_time / (total_compute_time + total_comm_time + 1e-6),
                    }
                )

        # Update training state with current epoch
        if VISUALIZATION_ENABLED and args.visualize and MPI.COMM_WORLD.Get_rank() == 0:
            update_training_state(epoch=iteration, iteration=0)

        # Train on batches
        batch_losses = []
        total_compute_time = 0
        total_comm_time = 0
        
        for batch_id in range(0, dataset.get_num_batches()):
            # Update iteration in visualization
            if VISUALIZATION_ENABLED and args.visualize and MPI.COMM_WORLD.Get_rank() == 0:
                update_training_state(epoch=iteration, iteration=batch_id)
                
            # Create schedule
            schedule = SCHEDULE_NAME_TO_CLS[args.schedule](
                num_micro_batches=N_MUBATCHES,
                num_stages=PP_tile_factor,
                stage_id=pp_comm.rank,
            )
            
            # Time the computation and communication
            compute_start = time.time()
            
            # Execute the schedule
            loss = worker.execute(schedule, batch_id)
            
            compute_end = time.time()
            compute_time = compute_end - compute_start
            
            # Measure communication time (AllReduce for DP)
            comm_start = time.time()
            if worker.dp_comm and worker.dp_comm.Get_size() > 1:
                worker.dp_comm.Barrier()
            comm_time = time.time() - comm_start
            
            # Accumulate times
            total_compute_time += compute_time
            total_comm_time += comm_time
            
            # Track loss
            if loss is not None:
                batch_losses.append(loss)
                current_loss = loss
                
            # Report per-batch metrics
            if VISUALIZATION_ENABLED and args.visualize and batch_id % 5 == 0:
                update_metrics(
                    rank=MPI.COMM_WORLD.Get_rank(),
                    metrics_dict={
                        'loss': loss if loss is not None else 0,
                        'compute_time': compute_time,
                        'comm_time': comm_time,
                        'utilization': compute_time / (compute_time + comm_time + 1e-6),
                    }
                )

        # Calculate average loss for the epoch
        if batch_losses:
            avg_loss = sum(batch_losses) / len(batch_losses)
            if MPI.COMM_WORLD.Get_rank() == 0:
                print(f"Epoch {iteration} average loss: {avg_loss:.4f}")

    # Final accuracy
    accuracy_result, _ = compute_accuracy(model, val_worker, val_dataset)
    if accuracy_result is not None:
        accuracy = accuracy_result * 100  # Convert to percentage
        print(
            f"Epoch: {EPOCHS}, Time Spent: {time.time() - start_time:.2f}s, Accuracy: {accuracy:.2f}%",
        )
        
        # Final metrics update
        if VISUALIZATION_ENABLED and args.visualize:
            update_metrics(
                rank=MPI.COMM_WORLD.Get_rank(),
                metrics_dict={
                    'accuracy': accuracy,
                    'loss': current_loss,
                    'throughput': GLOBAL_BATCH_SIZE / ((time.time() - start_time) / EPOCHS),
                    'compute_time': total_compute_time,
                    'comm_time': total_comm_time,
                    'utilization': total_compute_time / (total_compute_time + total_comm_time + 1e-6),
                }
            )

    # Sanity check: Make sure data parallel replicas have the same model weights
    assert_sync(dp_comm, get_model_hash(model))
    
    # Mark training as complete
    if VISUALIZATION_ENABLED and args.visualize and MPI.COMM_WORLD.Get_rank() == 0:
        mark_training_complete(success=True)
