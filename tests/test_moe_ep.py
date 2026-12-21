"""
Equivalence tests: EP-sharded MoE vs single-process reference MoE.

Run with:
    mpirun -n 2 python3 tests/test_moe_ep.py
    mpirun -n 4 python3 tests/test_moe_ep.py

Each scenario builds the same MoE two ways (EP-sharded across COMM_WORLD vs
single-process replicated on every rank) and asserts that forward outputs,
input gradients, router gradient, and per-expert gradients all match.

Two scenarios are run:
  - "no_drop"  capacity_factor=4.0  → no tokens are ever dropped
  - "drop"     capacity_factor=0.5  → drops are guaranteed; both paths must
                                      drop in the same order so results match

The "drop" scenario is what catches bugs in the per-expert capacity logic.
"""
import sys

import numpy as np
from mpi4py import MPI

from paranet.layers import MoE


IN_DIMS, HIDDEN, OUT_DIMS = 6, 12, 4
N_EXPERTS = 4
TOP_K = 2


def run_scenario(name, capacity_factor, T_local, seed, atol_loose=1e-4):
    comm = MPI.COMM_WORLD
    R = comm.Get_size()
    rank = comm.Get_rank()
    T_global = T_local * R

    assert N_EXPERTS % R == 0, f"n_experts={N_EXPERTS} must divide R={R}"

    rs = np.random.RandomState(seed)
    X_global = rs.normal(0, 1, (T_global, IN_DIMS)).astype(np.float32)
    dout_global = rs.normal(0, 1, (T_global, OUT_DIMS)).astype(np.float32)
    x_local = X_global[rank * T_local : (rank + 1) * T_local]
    dout_local = dout_global[rank * T_local : (rank + 1) * T_local]

    moe_ep = MoE(
        IN_DIMS, HIDDEN, OUT_DIMS, N_EXPERTS, TOP_K,
        capacity_factor=capacity_factor, aux_loss_coef=0.0,
        ep_comm=comm,
    )
    moe_ref = MoE(
        IN_DIMS, HIDDEN, OUT_DIMS, N_EXPERTS, TOP_K,
        capacity_factor=capacity_factor, aux_loss_coef=0.0,
        ep_comm=None,
    )
    moe_ep.train()
    moe_ref.train()

    # Init sanity ------------------------------------------------------
    assert np.allclose(moe_ep.router._params["W"].data,
                       moe_ref.router._params["W"].data), "router init mismatch"
    for local_e, expert in enumerate(moe_ep.experts):
        global_e = local_e * R + rank
        for li in range(len(expert.layers)):
            assert np.allclose(
                expert.layers[li]._params["W"].data,
                moe_ref.experts[global_e].layers[li]._params["W"].data,
            ), f"expert init mismatch r={rank} local={local_e} layer={li}"

    # Forward ----------------------------------------------------------
    y_local = moe_ep.forward(x_local, mubatch_id=0)
    y_gathered = comm.gather(y_local, root=0)
    y_ref = moe_ref.forward(X_global, mubatch_id=0)

    if rank == 0:
        y_ep_full = np.concatenate(y_gathered, axis=0)
        err = float(np.max(np.abs(y_ep_full - y_ref)))
        print(f"[{name}][forward] max |EP - ref| = {err:.2e}")
        assert np.allclose(y_ep_full, y_ref, atol=atol_loose), (
            f"[{name}] forward mismatch: max err {err}"
        )

    # Backward ---------------------------------------------------------
    dx_local = moe_ep.backward(dout_local, mubatch_id=0)
    dx_gathered = comm.gather(dx_local, root=0)
    dx_ref = moe_ref.backward(dout_global, mubatch_id=0)

    if rank == 0:
        dx_ep_full = np.concatenate(dx_gathered, axis=0)
        err = float(np.max(np.abs(dx_ep_full - dx_ref)))
        print(f"[{name}][backward d_inputs] max |EP - ref| = {err:.2e}")
        assert np.allclose(dx_ep_full, dx_ref, atol=atol_loose), (
            f"[{name}] d_inputs mismatch: max err {err}"
        )

    # Router grad: identical across peers AND equal to reference grad --
    rW_grad = moe_ep.router._params["W"].grad
    rb_grad = moe_ep.router._params["b"].grad
    rW_all = comm.gather(rW_grad.copy(), root=0)
    rb_all = comm.gather(rb_grad.copy(), root=0)
    if rank == 0:
        for r_ in range(1, R):
            assert np.allclose(rW_all[r_], rW_all[0], atol=1e-6), (
                f"[{name}] router W grad differs on rank {r_}"
            )
            assert np.allclose(rb_all[r_], rb_all[0], atol=1e-6), (
                f"[{name}] router b grad differs on rank {r_}"
            )
        ref_W = moe_ref.router._params["W"].grad
        ref_b = moe_ref.router._params["b"].grad
        err_W = float(np.max(np.abs(rW_all[0] - ref_W)))
        err_b = float(np.max(np.abs(rb_all[0] - ref_b)))
        print(f"[{name}][router grad] max |EP - ref| W={err_W:.2e} b={err_b:.2e}")
        assert np.allclose(rW_all[0], ref_W, atol=atol_loose), (
            f"[{name}] router W grad != reference: max err {err_W}"
        )
        assert np.allclose(rb_all[0], ref_b, atol=atol_loose), (
            f"[{name}] router b grad != reference: max err {err_b}"
        )

    # Per-expert grad: EP local expert grad == reference for the same global id
    for local_e, expert in enumerate(moe_ep.experts):
        global_e = local_e * R + rank
        for li, layer in enumerate(expert.layers):
            ref_layer = moe_ref.experts[global_e].layers[li]
            err_W = float(np.max(np.abs(
                layer._params["W"].grad - ref_layer._params["W"].grad
            )))
            assert np.allclose(
                layer._params["W"].grad, ref_layer._params["W"].grad,
                atol=atol_loose,
            ), (
                f"[{name}] expert W grad mismatch rank={rank} local_e={local_e} "
                f"global_e={global_e} layer={li} max_err={err_W}"
            )

    if rank == 0:
        print(f"[{name}] PASSED (R={R})")


def main():
    if MPI.COMM_WORLD.Get_rank() == 0:
        print(f"=== EP equivalence tests, world_size={MPI.COMM_WORLD.Get_size()} ===")

    # No-drop scenario: capacity is high, all tokens flow to their top-k experts
    run_scenario("no_drop", capacity_factor=4.0,  T_local=5, seed=20260425)

    # Drop scenario: capacity_factor=0.5 forces some tokens to be dropped per
    # expert. Both paths use the same global capacity formula and the same
    # row-major dropping order — outputs must still match.
    run_scenario("drop",    capacity_factor=0.5,  T_local=8, seed=20260426)

    if MPI.COMM_WORLD.Get_rank() == 0:
        print("ALL SCENARIOS PASSED")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print(f"FAIL on rank {MPI.COMM_WORLD.Get_rank()}: {e}", file=sys.stderr)
        MPI.COMM_WORLD.Abort(1)
