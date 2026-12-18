# SPDX-License-Identifier: Apache-2.0
"""Host side of a tensor-parallel group: the symmetric mailbox every rank maps.

One ``PeerGroup`` per rank owns an uncached device allocation (one block holds
every ``Scope.PEER`` buffer of the spec, ``DerivedTape.peer_bytes``) and maps
the allocations of the other ranks through HIP IPC.  The kernel receives
``table``, the base address of every rank's allocation as seen by this
process, and its own rank.

A rank is one process on one GPU, because a FlyDSL module is bound to the
device that was current at its first launch.  Handles and barriers go through
a ``torch.distributed`` group on the CPU (gloo).  A group of one rank
allocates locally and needs no process group.
"""

import ctypes

import torch
import torch.distributed as dist
from typing_extensions import Self

from .runtime_core import _hip_runtime

HANDLE_BYTES = 64
DEVICE_MALLOC_UNCACHED = 0x3
IPC_LAZY_ENABLE_PEER_ACCESS = 0x1
PAGE_BYTES = 4096  # an uncached allocation below 2 MiB must be a whole number of pages


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * HANDLE_BYTES)]


def _hip():
    hip = _hip_runtime()
    hip.hipIpcGetMemHandle.argtypes = [ctypes.POINTER(_IpcHandle), ctypes.c_void_p]
    hip.hipIpcOpenMemHandle.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        _IpcHandle,
        ctypes.c_uint,
    ]
    hip.hipIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
    hip.hipExtMallocWithFlags.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.c_uint,
    ]
    hip.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    hip.hipFree.argtypes = [ctypes.c_void_p]
    return hip


def _check(error: int, call: str) -> None:
    if error != 0:
        raise RuntimeError(f"{call} failed with hipError {error}")


class PeerGroup:
    """One rank's mailbox allocation, its mappings of the peers', and the peer table.

    Every rank of the group must construct one, with the same ``nbytes`` and
    ``ranks``, before any rank launches.  ``reset`` before each launch and
    ``close`` at the end are collective: every rank must call them.  As a
    context manager the group closes when the block ends normally; a rank that
    failed leaves its allocation to process exit, because its peers may no
    longer reach the barrier.
    """

    def __init__(
        self, nbytes: int, rank: int, ranks: int, group=None, device=None
    ) -> None:
        if nbytes <= 0:
            raise ValueError("nbytes must be positive")
        if not 0 <= rank < ranks:
            raise ValueError(f"rank {rank} is outside a group of {ranks}")
        self.nbytes = nbytes
        self.rank = rank
        self.ranks = ranks
        self.group = group
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if device is None
            else torch.device(device)
        )
        torch.cuda.set_device(self.device)
        self._hip = _hip()
        self._size = -(-nbytes // PAGE_BYTES) * PAGE_BYTES
        self._base = self._allocate()
        self._mapped: dict[int, int] = {}
        addresses = [0] * ranks
        addresses[rank] = self._base
        if ranks > 1:
            handle = _IpcHandle()
            _check(
                self._hip.hipIpcGetMemHandle(
                    ctypes.byref(handle), ctypes.c_void_p(self._base)
                ),
                "hipIpcGetMemHandle",
            )
            handles = [None] * ranks
            dist.all_gather_object(
                handles,
                bytes(ctypes.string_at(ctypes.byref(handle), HANDLE_BYTES)),
                group=group,
            )
            for peer, raw in enumerate(handles):
                if peer != rank:
                    addresses[peer] = self._mapped[peer] = self._open(raw)
        self.table = torch.tensor(addresses, dtype=torch.int64, device=self.device)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if exc_type is None:
            self.close()

    def _allocate(self) -> int:
        base = ctypes.c_void_p()
        _check(
            self._hip.hipExtMallocWithFlags(
                ctypes.byref(base), self._size, DEVICE_MALLOC_UNCACHED
            ),
            "hipExtMallocWithFlags",
        )
        return base.value

    def _open(self, raw: bytes) -> int:
        handle = _IpcHandle()
        ctypes.memmove(ctypes.byref(handle), raw, HANDLE_BYTES)
        mapped = ctypes.c_void_p()
        _check(
            self._hip.hipIpcOpenMemHandle(
                ctypes.byref(mapped), handle, IPC_LAZY_ENABLE_PEER_ACCESS
            ),
            "hipIpcOpenMemHandle",
        )
        return mapped.value

    def _barrier(self) -> None:
        if self.ranks > 1:
            dist.barrier(group=self.group)

    def reset(self) -> None:
        """Zero this rank's mailbox, so that no pair of an earlier launch can match a tag.

        The first barrier waits for every rank's previous kernel: a peer that
        timed out may still push into this mailbox until it exits.  The second
        keeps any rank from launching before every mailbox is zero.
        """

        if self._base is None:
            raise RuntimeError("PeerGroup is closed")
        torch.cuda.set_device(self.device)
        torch.cuda.synchronize()
        self._barrier()
        _check(
            self._hip.hipMemset(ctypes.c_void_p(self._base), 0, self._size), "hipMemset"
        )
        torch.cuda.synchronize()
        self._barrier()

    def close(self) -> None:
        if self._base is None:
            return
        torch.cuda.set_device(self.device)
        torch.cuda.synchronize()
        self._barrier()
        for mapped in self._mapped.values():
            _check(
                self._hip.hipIpcCloseMemHandle(ctypes.c_void_p(mapped)),
                "hipIpcCloseMemHandle",
            )
        self._mapped.clear()
        self._barrier()
        _check(self._hip.hipFree(ctypes.c_void_p(self._base)), "hipFree")
        self._base = None
