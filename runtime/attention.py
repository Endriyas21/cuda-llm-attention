"""PyTorch wrapper for the CUDA attention kernel."""
import ctypes
import os

import torch

MAX_W = 2048  # must match MAX_W in attention.cu

_lib = None


def _load():
    """Open libattention.so the first time it is needed."""
    global _lib
    if _lib is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        _lib = ctypes.CDLL(os.path.join(root, "build", "libattention.so"))
        _lib.run_attention.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
        _lib.run_attention.restype = None
    return _lib


def attention(q, K, V):
    """Attention for one new token.

    q: (jobs, D), K and V: (jobs, W, D). All fp16 tensors on the GPU.
    A job is one head of one request. Returns a (jobs, D) fp16 tensor.
    """
    jobs, W, D = K.shape
    if q.shape != (jobs, D) or V.shape != K.shape:
        raise ValueError("expected q (jobs, D) and K, V (jobs, W, D)")
    if not 1 <= W <= MAX_W:
        raise ValueError(f"W must be between 1 and {MAX_W}, got {W}")
    for name, x in (("q", q), ("K", K), ("V", V)):
        # The kernel reads raw memory, so a wrong type gives wrong answers silently.
        if x.dtype != torch.half or not x.is_cuda:
            raise TypeError(f"{name} must be an fp16 tensor on the GPU")

    # The kernel needs the numbers in one unbroken piece of memory.
    q, K, V = q.contiguous(), K.contiguous(), V.contiguous()
    out = torch.empty(jobs, D, dtype=torch.half, device=K.device)
    _load().run_attention(q.data_ptr(), K.data_ptr(), V.data_ptr(),
                          out.data_ptr(), jobs, W, D)
    return out
