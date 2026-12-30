"""Batched decode attention over a paged KV cache."""
import ctypes
import os

import torch

MAX_G, MAX_D = 8, 128  # must match decode_kernel.h
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")
_lib = None


def _load():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(os.path.join(BUILD, "libdecode.so"))
        _lib.run_decode.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 5
        _lib.run_merge.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4
        _lib.run_decode.restype = _lib.run_merge.restype = None
    return _lib


def generic(pointers, blocks, chunks, D, G, P, KVH):
    """Runs the version that was compiled ahead of time."""
    _load().run_decode(*pointers, chunks, D, G, P, KVH)


def decode(q, K, V, page_ids, page_starts, plan, run=generic):
    """Attention for one new token per request.

    q: (requests, heads, D). K, V: (pages, kv_heads, page_size, D). All fp16.
    Query head i uses KV head i // (heads // kv_heads).
    run picks the kernel: generic (above) or jit.run. Returns the shape of q.
    """
    R, H, D = q.shape
    _, KVH, P, _ = K.shape
    G = H // KVH
    if H % KVH or G > MAX_G:
        raise ValueError(f"heads must be 1 to {MAX_G} times kv_heads")
    if D % 32 or D > MAX_D or K.shape[3] != D or V.shape != K.shape:
        raise ValueError(f"head size must be 32, 64, 96 or {MAX_D} and match K and V")
    if R != plan.num_requests:
        raise ValueError("the plan was made for a different number of requests")
    if not (q.dtype == K.dtype == V.dtype == torch.half):
        raise TypeError("q, K and V must be fp16")
    if not (K.is_contiguous() and V.is_contiguous()):
        raise ValueError("K and V must be contiguous")

    q = q.contiguous()
    n = plan.num_chunks
    shape = (n, KVH, G)
    if plan.buffers is None or plan.buffers[1].shape != (*shape, D):
        plan.buffers = (torch.empty(*shape, 2, device=q.device),
                        torch.empty(*shape, D, device=q.device))
    part_ms, part_acc = plan.buffers
    out = torch.empty_like(q)
    pointers = [x.data_ptr() for x in (q, K, V, page_ids, page_starts, plan.req,
                                       plan.begin, plan.end, part_ms, part_acc)]
    run(pointers, n * KVH, n, D, G, P, KVH)
    _load().run_merge(part_ms.data_ptr(), part_acc.data_ptr(),
                      plan.first.data_ptr(), out.data_ptr(), R, D, G, KVH)
    return out
