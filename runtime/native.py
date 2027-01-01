"""Loads our C++ libraries and turns their error codes into Python errors."""
import ctypes
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")


class GpuError(RuntimeError):
    """A CUDA call failed. The GPU may be unusable for this process from now on."""


def load(name, functions):
    """functions: {name: argument types}. Each one raises GpuError if it returns an error."""
    lib = ctypes.CDLL(os.path.join(BUILD, f"lib{name}.so"))
    lib.last_error.restype = ctypes.c_char_p

    def check(code, function, arguments):
        if code:
            raise GpuError(lib.last_error().decode())

    for function, types in functions.items():
        f = getattr(lib, function)
        f.argtypes, f.restype, f.errcheck = types, ctypes.c_int, check
    return lib
