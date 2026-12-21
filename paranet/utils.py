from hashlib import sha1

import numpy as np
from mpi4py import MPI

from paranet.layers import Parameter


def rprint(*args, **kwargs):
    if MPI.COMM_WORLD.Get_rank() == 0:
        print(*args, **kwargs)


def get_model_hash(model):
    # this is probably not the most efficient way to do this, but it's
    # not straightforward to get a deterministic, content-based hash of a model's parameters
    hash_str = ""
    for param in model.parameters():
        if isinstance(param, Parameter):
            param = param.data

        # concat the strings to form a single hash later
        hash_str += sha1(param).hexdigest()
    # hash to concatenated strings
    return sha1(hash_str.encode("utf-8")).hexdigest()


def assert_sync(comm, model_hash):
    # check that all processes have the same model hash
    model_hash_all = comm.gather(model_hash, root=0)
    if comm.rank == 0 and len(set(model_hash_all)) > 1:
        raise ValueError("Model hash mismatch")


def make_comms(DP, PP, EP, world=None):
    """
    Build (dp_comm, pp_comm, ep_comm) for a 3D process grid of shape (DP, PP, EP).

    Rank layout:  rank = dp_idx * (PP*EP) + pp_idx * EP + ep_idx
    EP peers are contiguous (chattiest axis — Alltoallv every MoE layer).
    """
    if world is None:
        world = MPI.COMM_WORLD
    assert DP * PP * EP == world.Get_size(), (
        f"world={world.Get_size()} but DP*PP*EP={DP*PP*EP}"
    )
    rank = world.Get_rank()
    ep_idx = rank % EP
    pp_idx = (rank // EP) % PP
    dp_idx = rank // (EP * PP)

    # color = unique-per-group id; key = position within new comm
    ep_comm = world.Split(color=dp_idx * PP + pp_idx, key=ep_idx)
    pp_comm = world.Split(color=dp_idx * EP + ep_idx, key=pp_idx)
    dp_comm = world.Split(color=pp_idx * EP + ep_idx, key=dp_idx)

    assert ep_comm.Get_size() == EP
    assert pp_comm.Get_size() == PP
    assert dp_comm.Get_size() == DP
    return dp_comm, pp_comm, ep_comm, (dp_idx, pp_idx, ep_idx)


_NP_TO_MPI = {
    np.dtype(np.float32): MPI.FLOAT,
    np.dtype(np.float64): MPI.DOUBLE,
    np.dtype(np.int32): MPI.INT32_T,
    np.dtype(np.int64): MPI.INT64_T,
}


def alltoallv_v(comm, send_chunks, dtype=np.float32):
    """
    Variable-size all-to-all of arrays.

    `send_chunks` is a list of length comm.size; entry r is what to send to rank r.
    All chunks must share the same trailing shape (rows differ). 1D chunks are fine.
    Returns a list of length comm.size; entry s is what came from rank s.

    Two MPI calls: one Alltoall to exchange counts, one Alltoallv for payload.
    """
    R = comm.Get_size()
    assert len(send_chunks) == R

    # Discover trailing shape from any non-empty chunk
    trail_shape = ()
    for c in send_chunks:
        if c.size > 0:
            trail_shape = c.shape[1:]
            break
    row_size = int(np.prod(trail_shape, dtype=np.int64)) if trail_shape else 1

    # Build send-side counts/displs (in element units)
    sendcounts = np.zeros(R, dtype=np.int32)
    for r, c in enumerate(send_chunks):
        if c.size > 0:
            assert c.shape[1:] == trail_shape, (
                f"trailing shape mismatch on rank {comm.Get_rank()} dest={r}: "
                f"{c.shape[1:]} vs {trail_shape}"
            )
            sendcounts[r] = c.shape[0] * row_size
    sdispls = np.zeros(R, dtype=np.int32)
    if R > 1:
        sdispls[1:] = np.cumsum(sendcounts[:-1]).astype(np.int32)

    # Pack send buffer
    sendbuf = np.empty(int(sendcounts.sum()), dtype=dtype)
    for r, c in enumerate(send_chunks):
        if sendcounts[r] > 0:
            sendbuf[sdispls[r]:sdispls[r] + sendcounts[r]] = (
                np.ascontiguousarray(c, dtype=dtype).ravel()
            )

    # Exchange counts so receivers know how much to expect
    recvcounts = np.empty(R, dtype=np.int32)
    comm.Alltoall(sendcounts, recvcounts)
    rdispls = np.zeros(R, dtype=np.int32)
    if R > 1:
        rdispls[1:] = np.cumsum(recvcounts[:-1]).astype(np.int32)
    recvbuf = np.empty(int(recvcounts.sum()), dtype=dtype)

    mpi_dtype = _NP_TO_MPI[np.dtype(dtype)]
    comm.Alltoallv(
        [sendbuf, sendcounts, sdispls, mpi_dtype],
        [recvbuf, recvcounts, rdispls, mpi_dtype],
    )

    # Unpack into per-source chunks
    recv_chunks = []
    for s in range(R):
        cnt = int(recvcounts[s])
        n_rows = cnt // max(row_size, 1)
        if n_rows == 0:
            recv_chunks.append(np.empty((0,) + trail_shape, dtype=dtype))
        else:
            recv_chunks.append(
                recvbuf[rdispls[s]:rdispls[s] + cnt]
                .reshape((n_rows,) + trail_shape)
                .copy()
            )
    return recv_chunks