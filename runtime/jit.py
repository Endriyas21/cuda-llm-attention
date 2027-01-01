"""Builds a specialized decode kernel for each set of sizes, the first time it is used."""
import ctypes
import os
import shutil

import torch

from runtime.native import GpuError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_lib = None
_kernels = {}  # (D, G, P, KVH) -> compiled kernel


def _load():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(os.path.join(ROOT, "build", "libjit.so"))
        _lib.jit_error.restype = _lib.jit_ptx.restype = ctypes.c_char_p
        _lib.jit_load.restype = ctypes.c_void_p
        _lib.jit_run.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 5
    return _lib


def include_folders():
    """Where the CUDA headers are. Set CUDA_HOME if they are not found."""
    home = os.environ.get("CUDA_HOME")
    if not home:
        nvcc = shutil.which("nvcc")
        home = os.path.dirname(os.path.dirname(os.path.realpath(nvcc))) if nvcc else "/usr/local/cuda"
    base = os.path.join(home, "include")
    return [base, os.path.join(base, "cccl")]


def compile_ptx(D, G, P, KVH, arch):
    """Compile the kernel with the sizes written in as constants."""
    with open(os.path.join(ROOT, "src", "decode_kernel.h")) as f:
        source = f.read()
    options = [f"-DJIT_D={D}", f"-DJIT_G={G}", f"-DJIT_P={P}", f"-DJIT_KVH={KVH}",
               f"--gpu-architecture=compute_{arch}", "-std=c++17"]
    options += [f"-I{path}" for path in [os.path.join(ROOT, "src")] + include_folders()]
    array = (ctypes.c_char_p * len(options))(*[x.encode() for x in options])
    lib = _load()
    if lib.jit_compile(source.encode(), array, len(options)):
        raise RuntimeError("JIT compile failed:\n" + lib.jit_error().decode())
    return lib.jit_ptx().decode()


def run(pointers, blocks, chunks, D, G, P, KVH):
    """Pass this as decode(..., run=jit.run)."""
    lib = _load()
    key = (D, G, P, KVH)
    if key not in _kernels:
        major, minor = torch.cuda.get_device_capability()
        compile_ptx(D, G, P, KVH, f"{major}{minor}")
        kernel = lib.jit_load()
        if not kernel:
            raise GpuError("JIT load failed: " + lib.jit_error().decode())
        _kernels[key] = kernel
    array = (ctypes.c_void_p * 10)(*pointers)
    if lib.jit_run(_kernels[key], array, blocks, D, G, P, KVH):
        raise GpuError("JIT launch failed: " + lib.jit_error().decode())
