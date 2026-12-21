from abc import ABC, abstractmethod

import numpy as np
from numpy.random import MT19937, RandomState, SeedSequence

from paranet.functional import (
    linear,
    linear_grad,
    mse_loss_grad,
    relu,
    relu_grad,
    softmax,
    softmax_gradeff,
    softmax_grad,
)


class Parameter(ABC):
    """
    Encapsulates a numpy array and keeps track of its gradient.
    """

    def __init__(self, data: np.array, requires_grad: bool = True):
        self.data = data
        self.grad = np.zeros_like(data, dtype=np.float32)
        self.requires_grad = requires_grad

    def __repr__(self):
        return f"Parameter(shape={self.data.shape}, requires_grad={self.requires_grad})"


class Module(ABC):
    """
    A module is a stateful object, encapsulating a function and keeping track
    of the trainable parameters. It also keeps track of cached activations.
    """

    def __init__(self):
        self._params = {}
        self._cache = {}
        self._training = True

    def __call__(self, inputs, mubatch_id=0):
        return self.forward(inputs, mubatch_id=mubatch_id)

    @abstractmethod
    def forward(self, inputs: np.array, mubatch_id=0):
        raise NotImplementedError

    @abstractmethod
    def backward(self, dout: np.array, mubatch_id=0):
        raise NotImplementedError

    def train(self):
        self._training = True

    def eval(self):
        self._training = False

    def zero_grad(self):
        for param in self.parameters():
            param.grad.fill(0.0)

    def parameters(self):
        return list(self._params.values())


class ReLU(Module):
    def forward(self, inputs, mubatch_id=0):
        if self._training:
            self._cache[f"bitmask_{mubatch_id}"] = inputs > 0
        return relu(inputs)

    def backward(self, dout, mubatch_id=0):
        assert self._training
        dout = relu_grad(dout, self._cache[f"bitmask_{mubatch_id}"])
        del self._cache[f"bitmask_{mubatch_id}"]
        return dout

    def __repr__(self):
        return "ReLU()"


class Softmax(Module):
    def forward(self, inputs, mubatch_id=0):
        if self._training:
            # Cache the output instead of the input
            output = softmax(inputs)
            self._cache[f"output_{mubatch_id}"] = output
            return output
        return softmax(inputs)

    def backward(self, dout, mubatch_id=0):
        assert self._training
        # Use the cached output with our efficient gradient implementation
        dout = softmax_gradeff(dout, self._cache[f"output_{mubatch_id}"])
        del self._cache[f"output_{mubatch_id}"]
        return dout

    def __repr__(self):
        return "Softmax()"


class Linear(Module):
    def __init__(self, in_dims, out_dims, activation="relu"):
        super().__init__()
        assert activation is None or activation == "relu"

        # we want to get the same initial weights, no matter
        # if the model is distributed across workers or not
        rs = RandomState(MT19937(SeedSequence(in_dims + out_dims * 1337)))

        self.activation = ReLU() if activation == "relu" else None
        # Cast AFTER the divide — dividing a float32 array by np.sqrt(int)
        # (a python float64) promotes the result back to float64 silently,
        # which corrupts MPI Send/Recv buffer-size assumptions downstream.
        self._params["W"] = Parameter(
            (rs.normal(0.0, 1.0, (out_dims, in_dims)) / np.sqrt(in_dims))
            .astype(np.float32)
        )
        self._params["b"] = Parameter(np.zeros((1, out_dims), dtype=np.float32))

    def forward(self, inputs, mubatch_id=0):
        if self._training:
            self._cache[f"input_{mubatch_id}"] = inputs
        result = linear(inputs, self._params["W"].data, self._params["b"].data)

        if self.activation:
            return self.activation(result, mubatch_id)
        return result

    def backward(self, dout, mubatch_id=0):
        assert self._training

        if self.activation:
            dout = self.activation.backward(dout, mubatch_id)

        dout, dW, db = linear_grad(
            dout, self._cache[f"input_{mubatch_id}"], self._params["W"].data
        )

        # accumulate gradients
        self._params["W"].grad += dW
        self._params["b"].grad += db

        del self._cache[f"input_{mubatch_id}"]
        return dout

    def __repr__(self):
        return f"Linear({self._params['W'].data.shape[1]}->{self._params['W'].data.shape[0]}, act: {self.activation})"


class MSELoss(Module):
    def __init__(self, batch_size: int):
        super().__init__()
        self.batch_size = batch_size

    # You don't need to calculate the loss to compute the gradient
    # so we just don't do it
    def forward(self, input: np.array, mubatch_id=0):
        if self._training:
            self._cache[f"input_{mubatch_id}"] = input
        return input

    def backward(self, target, mubatch_id=0):
        assert self._training
        dout = mse_loss_grad(
            self._cache[f"input_{mubatch_id}"], target, self.batch_size
        )
        del self._cache[f"input_{mubatch_id}"]
        return dout

    def __repr__(self):
        return f"MSELoss()"


class Sequential(Module):
    def __init__(self, layers: list[Module]):
        super().__init__()
        self.layers = layers
        self._grad_hooks = []
        self._post_grad_hooks = []

    def forward(self, inputs, mubatch_id=0):
        result = inputs
        for layer in self.layers:
            result = layer(result, mubatch_id)
        return result

    def register_grad_hook(self, hook):
        """
        Register a hook to be run when the gradient for a parameter has been calculated
        """
        assert id not in self._grad_hooks
        self._grad_hooks.append(hook)

    def reset_grad_hooks(self):
        self._grad_hooks = []

    def register_post_grad_hook(self, hook):
        """
        Register a hook to be run before returning from the backwards()-function
        """
        self._post_grad_hooks.append(hook)

    def reset_post_grad_hooks(self):
        self._post_grad_hooks = []

    def backward(self, dout, mubatch_id=0):
        result = dout
        for layer in reversed(self.layers):
            result = layer.backward(result, mubatch_id)

            for hook in self._grad_hooks:
                for param in layer.parameters():
                    hook(param)

        for hook in self._post_grad_hooks:
            hook(self.parameters())

        return result

    def train(self):
        self._training = True
        for l in self.layers:
            l.train()

    def eval(self):
        self._training = False
        for l in self.layers:
            l.eval()

    def zero_grad(self):
        for l in self.layers:
            l.zero_grad()

    def parameters(self):
        result = []
        for l in self.layers:
            result += l.parameters()
        return result


class MLP(Sequential):
    def __init__(self, sizes: list[int], stage_idx, n_stages, batch_size):
        """
        :param batch_size: The total batch size. This is necessary for rescaling the
            loss while operating on DP-slices & μBatches
        """
        assert len(sizes) % n_stages == 0
        stage_size = len(sizes) // n_stages

        # construct & init local layers
        is_last_stage = stage_idx == n_stages - 1
        local_sizes = sizes[
            stage_idx
            * stage_size : min(len(sizes), stage_size * stage_idx + stage_size + 1)
        ]
        layers = [
            Linear(
                local_sizes[i],
                local_sizes[i + 1],
                activation=None
                if i == len(local_sizes) - 2 and is_last_stage
                else "relu",
            )
            for i in range(len(local_sizes) - 1)
        ]
        if is_last_stage:
            layers.append(Softmax())
            layers.append(MSELoss(batch_size=batch_size))
        super().__init__(layers)

        print(layers)

        self.in_dim = local_sizes[0]
        # softmax & losses don't change output dimensions
        self.out_dim = local_sizes[-1]

class MoE(Module):
    """
    Sparse top-k mixture of experts (Switch / GShard-style).

    Each expert is a 2-layer MLP. A Linear router scores experts per token,
    only the top-k experts are evaluated, and their outputs are gated-summed.
    Aux load-balancing loss (Switch) is added so the router doesn't collapse.

    """

    def __init__(
        self,
        in_dims,
        hidden_dims,
        out_dims,
        n_experts,
        top_k,
        capacity_factor: float = 1.25,
        aux_loss_coef: float = 0.01,
        ep_comm=None,
    ):
        super().__init__()
        assert 1 <= top_k <= n_experts
        self.in_dims = in_dims
        self.hidden_dims = hidden_dims
        self.out_dims = out_dims
        self.n_experts = n_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor
        self.aux_loss_coef = aux_loss_coef

        self.ep_comm = ep_comm
        self.ep_size = ep_comm.Get_size() if ep_comm is not None else 1
        self.ep_rank = ep_comm.Get_rank() if ep_comm is not None else 0
        if self.ep_size > 1:
            assert n_experts % self.ep_size == 0, (
                f"n_experts={n_experts} must divide ep_size={self.ep_size}"
            )

        # The router is replicated across EP peers. It must produce identical
        # weights on every peer (deterministic Linear init handles that for us)
        # and its gradient is allreduced across ep_comm in backward.
        self.router = Linear(in_dims, n_experts, activation=None)

        # Each rank owns experts whose global id satisfies (e % ep_size) == ep_rank.
        # local_e ↔ global_e mapping: global = local * ep_size + ep_rank
        self.n_local_experts = n_experts // self.ep_size
        self.experts = [
            Sequential([
                Linear(in_dims, hidden_dims, activation="relu"),
                Linear(hidden_dims, out_dims, activation=None),
            ])
            for _ in range(self.n_local_experts)
        ]
        # Linear seeds itself deterministically from (in,out), which would make
        # every expert identical. Re-seed each by GLOBAL expert id so EP sharded
        # weights match a single-process MoE with the same n_experts.
        for local_e, expert in enumerate(self.experts):
            global_e = self._local_to_global(local_e)
            self._reinit_expert(expert, global_e)

        # Tag every MoE parameter so an external (training-loop) EP-allreduce
        # pass skips them: experts are sharded across EP (different per rank),
        # and the router is allreduced inside _backward_ep already.
        if self.ep_size > 1:
            for p in self.router.parameters():
                p._skip_ep_allreduce = True
            for expert in self.experts:
                for p in expert.parameters():
                    p._skip_ep_allreduce = True

        self.last_aux_loss = 0.0

    def _local_to_global(self, local_e):
        return local_e * self.ep_size + self.ep_rank

    def _reinit_expert(self, expert, expert_idx):
        base = (self.in_dims + self.out_dims * 1337) * (expert_idx + 1) * 9973
        for li, layer in enumerate(expert.layers):
            rs = RandomState(MT19937(SeedSequence(base ^ (li * 31))))
            W = layer._params["W"]
            in_d = W.data.shape[1]
            W.data[...] = (
                rs.normal(0.0, 1.0, W.data.shape).astype(np.float32) / np.sqrt(in_d)
            )

    def forward(self, inputs, mubatch_id=0):
        if self.ep_size == 1:
            return self._forward_local(inputs, mubatch_id)
        return self._forward_ep(inputs, mubatch_id)

    def backward(self, dout, mubatch_id=0):
        if self.ep_size == 1:
            return self._backward_local(dout, mubatch_id)
        return self._backward_ep(dout, mubatch_id)

    def _forward_local(self, inputs, mubatch_id=0):
        T = inputs.shape[0]
        E, k = self.n_experts, self.top_k
        capacity = int(np.ceil(self.capacity_factor * T * k / E))

        router_logits = self.router(inputs, mubatch_id)
        gates = softmax(router_logits)                              # (T, E)

        # stable top-k so EP peers (later) make identical routing decisions
        top_k_idx = np.argsort(-gates, axis=-1, kind="stable")[:, :k]
        rows = np.arange(T)[:, None]
        top_k_gates_raw = gates[rows, top_k_idx]                    # (T, k)
        denom = top_k_gates_raw.sum(axis=-1, keepdims=True) + 1e-9
        top_k_gates = top_k_gates_raw / denom                       # (T, k)

        out = np.zeros((T, self.out_dims), dtype=np.float32)
        dispatch = []
        expert_outs = [None] * E
        n_assigned = 0
        n_dropped = 0

        for e in range(E):
            tok_idx, slot_idx = np.where(top_k_idx == e)
            n_assigned += tok_idx.size
            if tok_idx.size > capacity:
                n_dropped += tok_idx.size - capacity
                tok_idx = tok_idx[:capacity]
                slot_idx = slot_idx[:capacity]
            dispatch.append((tok_idx, slot_idx))
            if tok_idx.size == 0:
                continue
            expert_in = inputs[tok_idx]
            expert_out = self.experts[e](expert_in, mubatch_id)
            expert_outs[e] = expert_out
            w = top_k_gates[tok_idx, slot_idx][:, None]
            np.add.at(out, tok_idx, expert_out * w)

        # Switch aux load-balancing loss: α · E · Σ_e f_e · P_e
        counts = np.array([d[0].size for d in dispatch], dtype=np.float32)
        f = counts / max(n_assigned, 1)
        P = gates.mean(axis=0)
        aux_loss = self.aux_loss_coef * E * float((f * P).sum())
        self.last_aux_loss = aux_loss

        if self._training:
            self._cache[f"inputs_{mubatch_id}"]      = inputs
            self._cache[f"gates_{mubatch_id}"]       = gates
            self._cache[f"top_k_idx_{mubatch_id}"]   = top_k_idx
            self._cache[f"top_k_gates_{mubatch_id}"] = top_k_gates
            self._cache[f"denom_{mubatch_id}"]       = denom
            self._cache[f"dispatch_{mubatch_id}"]    = dispatch
            self._cache[f"expert_outs_{mubatch_id}"] = expert_outs
            self._cache[f"f_{mubatch_id}"]           = f
            self._cache[f"n_dropped_{mubatch_id}"]   = n_dropped
            self._cache[f"aux_loss_{mubatch_id}"]    = aux_loss

        return out

    def _backward_local(self, dout, mubatch_id=0):
        assert self._training
        inputs       = self._cache[f"inputs_{mubatch_id}"]
        gates        = self._cache[f"gates_{mubatch_id}"]
        top_k_idx    = self._cache[f"top_k_idx_{mubatch_id}"]
        top_k_gates  = self._cache[f"top_k_gates_{mubatch_id}"]
        denom        = self._cache[f"denom_{mubatch_id}"]
        dispatch     = self._cache[f"dispatch_{mubatch_id}"]
        expert_outs  = self._cache[f"expert_outs_{mubatch_id}"]
        f            = self._cache[f"f_{mubatch_id}"]

        T = inputs.shape[0]
        E = self.n_experts

        d_inputs = np.zeros_like(inputs)
        d_top_k_gates = np.zeros_like(top_k_gates)                   # (T, k)

        for e in range(E):
            tok_idx, slot_idx = dispatch[e]
            if tok_idx.size == 0:
                continue
            d_out_e = dout[tok_idx]                                  # (n_e, out_dims)
            expert_out = expert_outs[e]                              # (n_e, out_dims)

            # gate grad: ∂L/∂g_renorm[t,j] += <expert_out[t], dout[t]>
            d_top_k_gates[tok_idx, slot_idx] += (d_out_e * expert_out).sum(axis=-1)

            # expert grad: scale incoming dout by the gate weight
            w = top_k_gates[tok_idx, slot_idx][:, None]
            d_expert_in = self.experts[e].backward(d_out_e * w, mubatch_id)
            np.add.at(d_inputs, tok_idx, d_expert_in)

        # backprop through top-k renormalization  g_renorm = g_raw / S
        weighted = (d_top_k_gates * top_k_gates).sum(axis=-1, keepdims=True)
        d_top_k_gates_raw = (d_top_k_gates - weighted) / denom

        # scatter into full gate gradient. top-k slots within a token point to
        # distinct experts → no collision under put_along_axis.
        d_gates = np.zeros_like(gates)
        np.put_along_axis(d_gates, top_k_idx, d_top_k_gates_raw, axis=-1)

        # aux loss contributes ∂L_aux/∂g[t,e] = α · E · f_e / T (f_e treated constant)
        d_gates += (self.aux_loss_coef * E / T) * f                  # (E,) broadcasts

        # softmax → router → input
        d_router_logits = softmax_gradeff(d_gates, gates)
        d_inputs += self.router.backward(d_router_logits, mubatch_id)

        for key in ("inputs", "gates", "top_k_idx", "top_k_gates",
                    "denom", "dispatch", "expert_outs", "f",
                    "n_dropped", "aux_loss"):
            del self._cache[f"{key}_{mubatch_id}"]

        return d_inputs

    
    # Algorithm (forward):
    #   1. Router runs locally. The router is replicated across ep_comm peers
    #      (identical weights → each rank routes its own tokens).
    #   2. For each (token, slot), the destination rank is `expert_id % ep_size`.
    #   3. Alltoallv tokens to their destination ranks; alltoallv local-expert-ids
    #      alongside (one int per token, telling the receiver which local expert
    #      to run on it).
    #   4. Receiving rank groups received tokens by local expert, applies per-
    #      expert capacity (with global-T-derived limit), runs the expert.
    #   5. Reverse Alltoallv: send raw expert outputs back to the originating
    #      rank in the same order they arrived.
    #   6. Origin combines: weight by gate, scatter-add across the k slots.
    #
    # Backward mirrors the same comm pattern:
    #   - Origin computes the gate-grad locally (it has expert_outs from forward).
    #   - dout (scaled by gate) is alltoallv'd to where the expert lives.
    #   - Expert runs its local backward; produces d_input per received row.
    #   - Reverse alltoallv sends those d_inputs back; origin scatters into d_x.
    #   - Router backward runs locally, then router.grad is allreduced over ep_comm.

    def _forward_ep(self, inputs, mubatch_id=0):
        from mpi4py import MPI
        from paranet.utils import alltoallv_v

        R = self.ep_size
        T = inputs.shape[0]
        E, k = self.n_experts, self.top_k
        D_in, D_out = self.in_dims, self.out_dims

        # Capacity uses GLOBAL token count so EP and single-process drop the same.
        T_global = self.ep_comm.allreduce(T, op=MPI.SUM)
        capacity = int(np.ceil(self.capacity_factor * T_global * k / E))

        # ---- Router + top-k (local) -----------------------------------
        router_logits = self.router(inputs, mubatch_id)
        gates = softmax(router_logits)
        top_k_idx = np.argsort(-gates, axis=-1, kind="stable")[:, :k]
        rows = np.arange(T)[:, None]
        top_k_gates_raw = gates[rows, top_k_idx]
        denom = top_k_gates_raw.sum(axis=-1, keepdims=True) + 1e-9
        top_k_gates = top_k_gates_raw / denom

        # ---- Bucket dispatch by destination rank ----------------------
        dest_rank = top_k_idx % R                                       # (T, k)
        send_tokens = []
        send_local_eid = []
        origin_idx = []  # per dest: (n_dr, 2) array of (t_local, slot) for backward scatter
        for dr in range(R):
            mask = (dest_rank == dr)
            t_idx, slot_idx = np.where(mask)
            global_eid = top_k_idx[t_idx, slot_idx]
            local_eid = (global_eid // R).astype(np.int32)
            send_tokens.append(inputs[t_idx])                            # (n_dr, D_in)
            send_local_eid.append(local_eid)                             # (n_dr,)
            origin_idx.append(
                np.stack([t_idx, slot_idx], axis=-1).astype(np.int64)
                if t_idx.size else np.empty((0, 2), dtype=np.int64)
            )

        # ---- Alltoallv tokens + local expert ids ----------------------
        recv_tokens = alltoallv_v(self.ep_comm, send_tokens, np.float32)
        recv_local_eid = alltoallv_v(self.ep_comm, send_local_eid, np.int32)

        # Concatenate received-from-all-sources, remembering source for return path
        sources = np.concatenate(
            [np.full(t.shape[0], s, dtype=np.int32) for s, t in enumerate(recv_tokens)]
        ) if recv_tokens else np.empty(0, dtype=np.int32)
        all_tokens = (
            np.concatenate(recv_tokens, axis=0)
            if any(t.size for t in recv_tokens)
            else np.empty((0, D_in), dtype=np.float32)
        )
        all_local_eid = (
            np.concatenate(recv_local_eid, axis=0)
            if any(e.size for e in recv_local_eid)
            else np.empty(0, dtype=np.int32)
        )

        # ---- Run local experts on received tokens ---------------------
        n_recv = all_tokens.shape[0]
        out_per_recv = np.zeros((n_recv, D_out), dtype=np.float32)
        n_dropped = 0
        expert_dispatch_local = []  # per local_e: indices into all_tokens that ran
        for local_e in range(self.n_local_experts):
            sel = np.where(all_local_eid == local_e)[0]
            if sel.size > capacity:
                n_dropped += sel.size - capacity
                sel = sel[:capacity]
            expert_dispatch_local.append(sel)
            if sel.size == 0:
                continue
            expert_in = all_tokens[sel]
            expert_out = self.experts[local_e](expert_in, mubatch_id)
            out_per_recv[sel] = expert_out
        # Tokens not selected (dropped) keep zero output → they contribute nothing.

        # ---- Reverse Alltoallv: split out_per_recv by source rank -----
        send_back = [out_per_recv[sources == s] for s in range(R)]
        recv_back = alltoallv_v(self.ep_comm, send_back, np.float32)

        # ---- Combine on origin: weight by gate, scatter-add ------------
        out = np.zeros((T, D_out), dtype=np.float32)
        for dr in range(R):
            ob = recv_back[dr]                                          # (n_dr, D_out)
            oi = origin_idx[dr]
            if oi.shape[0] == 0:
                continue
            t_idx = oi[:, 0]
            slot_idx = oi[:, 1]
            w = top_k_gates[t_idx, slot_idx][:, None]
            np.add.at(out, t_idx, ob * w)

        # ---- Aux load-balancing loss (per-rank; gradient gets averaged
        #      via router-grad allreduce in backward) -------------------
        counts_per_global = np.zeros(E, dtype=np.float32)
        np.add.at(counts_per_global, top_k_idx.ravel(), 1.0)
        f_local = counts_per_global / max(top_k_idx.size, 1)
        P = gates.mean(axis=0)
        aux_loss = self.aux_loss_coef * E * float((f_local * P).sum())
        self.last_aux_loss = aux_loss

        if self._training:
            self._cache[f"inputs_{mubatch_id}"]                  = inputs
            self._cache[f"gates_{mubatch_id}"]                   = gates
            self._cache[f"top_k_idx_{mubatch_id}"]               = top_k_idx
            self._cache[f"top_k_gates_{mubatch_id}"]             = top_k_gates
            self._cache[f"denom_{mubatch_id}"]                   = denom
            self._cache[f"origin_idx_{mubatch_id}"]              = origin_idx
            self._cache[f"recv_back_{mubatch_id}"]               = recv_back
            self._cache[f"sources_{mubatch_id}"]                 = sources
            self._cache[f"expert_dispatch_local_{mubatch_id}"]   = expert_dispatch_local
            self._cache[f"f_{mubatch_id}"]                       = f_local
            self._cache[f"n_dropped_{mubatch_id}"]               = n_dropped
            self._cache[f"aux_loss_{mubatch_id}"]                = aux_loss

        return out

    def _backward_ep(self, dout, mubatch_id=0):
        from mpi4py import MPI
        from paranet.utils import alltoallv_v

        assert self._training
        inputs              = self._cache[f"inputs_{mubatch_id}"]
        gates               = self._cache[f"gates_{mubatch_id}"]
        top_k_idx           = self._cache[f"top_k_idx_{mubatch_id}"]
        top_k_gates         = self._cache[f"top_k_gates_{mubatch_id}"]
        denom               = self._cache[f"denom_{mubatch_id}"]
        origin_idx          = self._cache[f"origin_idx_{mubatch_id}"]
        recv_back           = self._cache[f"recv_back_{mubatch_id}"]
        sources             = self._cache[f"sources_{mubatch_id}"]
        expert_dispatch_local = self._cache[f"expert_dispatch_local_{mubatch_id}"]
        f_local             = self._cache[f"f_{mubatch_id}"]

        R = self.ep_size
        T = inputs.shape[0]
        E = self.n_experts
        D_in, D_out = self.in_dims, self.out_dims

        # ---- Origin-side: gate gradient + d_expert_out to send back ----
        d_top_k_gates = np.zeros_like(top_k_gates)
        send_d_expert_out = []
        for dr in range(R):
            oi = origin_idx[dr]
            ob = recv_back[dr]                                          # raw expert outputs
            if oi.shape[0] == 0:
                send_d_expert_out.append(np.empty((0, D_out), dtype=np.float32))
                continue
            t_idx = oi[:, 0]
            slot_idx = oi[:, 1]
            d_out_e = dout[t_idx]
            # gate grad: ∂L/∂g_renorm[t,j] += <expert_out[t,j], dout[t]>
            d_top_k_gates[t_idx, slot_idx] += (d_out_e * ob).sum(axis=-1)
            # gradient flowing into the expert is dout scaled by the gate weight
            w = top_k_gates[t_idx, slot_idx][:, None]
            send_d_expert_out.append(d_out_e * w)

        # ---- Alltoallv d_expert_out to where the expert lives ---------
        recv_d_expert_out = alltoallv_v(self.ep_comm, send_d_expert_out, np.float32)
        all_d_expert_out = (
            np.concatenate(recv_d_expert_out, axis=0)
            if any(t.size for t in recv_d_expert_out)
            else np.empty((0, D_out), dtype=np.float32)
        )

        # ---- Run local expert backward → d_input per received row -----
        all_d_in = np.zeros((all_d_expert_out.shape[0], D_in), dtype=np.float32)
        for local_e in range(self.n_local_experts):
            sel = expert_dispatch_local[local_e]
            if sel.size == 0:
                continue
            d_in_e = self.experts[local_e].backward(all_d_expert_out[sel], mubatch_id)
            all_d_in[sel] = d_in_e
        # Dropped rows in all_d_in remain zero → no input grad for those.

        # ---- Reverse Alltoallv: send d_inputs back to origin ----------
        send_back_d_in = [all_d_in[sources == s] for s in range(R)]
        recv_d_in_back = alltoallv_v(self.ep_comm, send_back_d_in, np.float32)

        # ---- Scatter d_inputs at origin -------------------------------
        d_inputs = np.zeros_like(inputs)
        for dr in range(R):
            d_in_back = recv_d_in_back[dr]
            oi = origin_idx[dr]
            if oi.shape[0] == 0:
                continue
            t_idx = oi[:, 0]
            np.add.at(d_inputs, t_idx, d_in_back)

        # ---- Renormalization → d_gates → softmax → router -------------
        weighted = (d_top_k_gates * top_k_gates).sum(axis=-1, keepdims=True)
        d_top_k_gates_raw = (d_top_k_gates - weighted) / denom
        d_gates = np.zeros_like(gates)
        np.put_along_axis(d_gates, top_k_idx, d_top_k_gates_raw, axis=-1)
        d_gates += (self.aux_loss_coef * E / T) * f_local

        d_router_logits = softmax_gradeff(d_gates, gates)
        d_inputs += self.router.backward(d_router_logits, mubatch_id)

        # ---- Allreduce router grads across ep_comm (router is replicated).
        # Each rank's grad is the per-rank slice of the global router grad,
        # already correctly scaled because MSELoss divides by the global batch
        # size. SUM reconstructs the true global grad — do NOT average.
        for p in self.router.parameters():
            if p.requires_grad:
                self.ep_comm.Allreduce(MPI.IN_PLACE, p.grad, op=MPI.SUM)

        for key in ("inputs", "gates", "top_k_idx", "top_k_gates", "denom",
                    "origin_idx", "recv_back", "sources",
                    "expert_dispatch_local", "f", "n_dropped", "aux_loss"):
            self._cache.pop(f"{key}_{mubatch_id}", None)

        return d_inputs

    def parameters(self):
        ps = list(self.router.parameters())
        for e in self.experts:
            ps += e.parameters()
        return ps

    def zero_grad(self):
        self.router.zero_grad()
        for e in self.experts:
            e.zero_grad()

    def train(self):
        self._training = True
        self.router.train()
        for e in self.experts:
            e.train()

    def eval(self):
        self._training = False
        self.router.eval()
        for e in self.experts:
            e.eval()

    def __repr__(self):
        return (f"MoE(in={self.in_dims}, hidden={self.hidden_dims}, "
                f"out={self.out_dims}, n_experts={self.n_experts}, "
                f"top_k={self.top_k})")