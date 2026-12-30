"""Wrappers for the fused kernels in src/fused.cu."""
import ctypes
import os

import torch

BUILD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build")
_lib = None


def _load():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(os.path.join(BUILD, "libfused.so"))
        _lib.run_norm.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_float]
        _lib.run_prepare.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5
        _lib.run_norm.restype = _lib.run_prepare.restype = None
    return _lib


def rms_norm(x, weight, eps):
    """x: (rows, N) and weight: (N,), both fp16. Same result as the model's RMSNorm."""
    if not (x.dtype == weight.dtype == torch.half and x.is_contiguous()):
        raise ValueError("rms_norm needs contiguous fp16 tensors")
    out = torch.empty_like(x)
    _load().run_norm(x.data_ptr(), weight.data_ptr(), out.data_ptr(), *x.shape, eps)
    return out


def prepare(qkv, cosine, sine, pages, slots, K, V, heads):
    """Rotate q and k, and store k and v in the cache. Returns q: (rows, heads, D).

    pages and slots must be int32, cosine and sine fp32, everything else fp16.
    """
    _, KVH, P, D = K.shape
    rows = len(qkv)
    if qkv.shape[1] != (heads + 2 * KVH) * D or cosine.shape != (rows, D // 2):
        raise ValueError("the shapes of qkv, cosine and the cache do not fit together")
    if not (qkv.dtype == K.dtype == V.dtype == torch.half and qkv.is_contiguous()):
        raise ValueError("prepare needs contiguous fp16 tensors")
    if not (pages.dtype == slots.dtype == torch.int32 and cosine.dtype == sine.dtype == torch.float):
        raise TypeError("pages and slots must be int32, cosine and sine fp32")
    q = torch.empty(rows, heads, D, dtype=torch.half, device=qkv.device)
    _load().run_prepare(*(x.data_ptr() for x in (qkv, cosine, sine, pages, slots, q, K, V)),
                        rows, heads, KVH, D, P)
    return q
