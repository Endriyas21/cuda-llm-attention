"""Compares the direct NCCL call with torch.distributed: torchrun --nproc-per-node 2 -m tests.test_direct_reduce"""
import torch

from runtime import parallel


def main():
    rank, size = parallel.start()
    if size < 2:
        raise SystemExit("start this with torchrun --nproc-per-node 2")
    for rows, n in ((1, 1), (3, 7), (32, 2048), (128, 3584)):
        for turn in range(20):
            torch.manual_seed(1000 * turn + rank)
            x = torch.randn(rows, n, device="cuda").half()
            y = x.clone()
            # GPU work right before and after shows whether the call keeps its place in line.
            want = parallel.torch_all_reduce(x * 2) + 1
            got = parallel.all_reduce(y.mul_(2)) + 1
            assert torch.equal(got, want), f"direct call differs for {(rows, n)}"
            parallel.same_everywhere(got, "the sums")
    if rank == 0:
        print("direct NCCL call: same sums as torch.distributed")
    parallel.stop()


if __name__ == "__main__":
    main()
