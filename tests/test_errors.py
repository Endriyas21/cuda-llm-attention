"""Makes the GPU fail on purpose. Needs a GPU."""
import os
import subprocess
import sys

import torch

from runtime import fused, jit
from runtime.decode import generic
from runtime.engine import Engine
from runtime.native import GpuError
from runtime.server import Code, ModelBackend, Server, State
from tests.test_engine import tiny


def server(num_pages, run=generic):
    engine = Engine(tiny("qwen2").half().cuda(), num_pages=num_pages, run=run)
    return Server(ModelBackend(engine), debug=True)


def test_launch_error():
    """A launch with 0 blocks is an error, but the GPU can go on afterwards."""
    x = torch.randn(4, 64).half().cuda()
    try:
        fused._load().run_norm(x.data_ptr(), x.data_ptr(), x.data_ptr(), 0, 64, 1e-6)
    except GpuError as error:
        assert "fused.cu:" in str(error), error
        print("launch error reported:", error)
    else:
        raise AssertionError("a launch with 0 blocks gave no error")
    fused.rms_norm(x, x[0].contiguous(), 1e-6)


def test_server(run, name):
    """Few pages, so that requests are preempted, with the real kernels."""
    s = server(10, run)
    requests = [s.submit(torch.randint(0, 300, (n,)).tolist(), 40) for n in (30, 9, 41, 14, 26)]
    while s.step():
        pass
    assert all(r.state is State.FINISHED for r in requests), s.failure
    assert s.preemptions > 0
    print(f"server with the {name} kernel: all requests finished, {s.preemptions} preemptions")


def crash():
    """Sends the kernel to memory that does not exist. This process's GPU access is lost."""
    s = server(64)
    requests = [s.submit([1, 2, 3], 20) for _ in range(3)]
    s.step()
    good_table = s.pages.table

    def bad_table(rids):
        ids, starts = good_table(rids)
        return ids + 2 ** 30, starts

    s.pages.table = bad_table
    while s.step():
        pass
    assert s.failure
    assert all(r.state is State.FAILED and r.error is Code.ENGINE_FAILED for r in requests)
    assert not s.pages.pages and s.submit([1], 1).error is Code.ENGINE_FAILED
    print("GPU crash: every request failed with a message, new ones are rejected")
    print("  message:", s.failure.splitlines()[0][:150], flush=True)
    os._exit(0)  # a normal exit would try to use the broken GPU context


def main():
    if "--crash" in sys.argv:
        crash()
    test_launch_error()
    test_server(generic, "generic")
    test_server(jit.run, "JIT")
    # In its own process, because the crash cannot be undone.
    return subprocess.run([sys.executable, "-m", "tests.test_errors", "--crash"], timeout=300).returncode


if __name__ == "__main__":
    sys.exit(main())
