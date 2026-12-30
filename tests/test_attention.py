"""Compares the kernel with PyTorch's attention on 60 input sizes, plus large scores."""
import sys

import torch
import torch.nn.functional as F

from runtime.attention import attention

LIMIT = 0.005  # the biggest gap we accept (fp16 rounds, so it is never 0)


def biggest_gap(jobs, W, D, size=1.0):
    """Largest difference from PyTorch. size multiplies q and K to get bigger scores."""
    q = (torch.randn(jobs, D) * size).half().cuda()
    K = (torch.randn(jobs, W, D) * size).half().cuda()
    V = torch.randn(jobs, W, D).half().cuda()
    mine = attention(q, K, V).float()
    theirs = F.scaled_dot_product_attention(
        q.float()[:, None, :], K.float(), V.float())[:, 0, :]
    return (mine - theirs).abs().max().item()


def main():
    torch.manual_seed(0)
    cases = [(jobs, W, D, 1.0) for jobs in [1, 8, 32, 128]
             for W in [1, 5, 100, 1000, 2048] for D in [32, 64, 128]]
    # Scores in the hundreds. exp() of these overflows unless the kernel
    # subtracts the biggest score first.
    cases += [(8, W, 64, 10.0) for W in [1, 100, 2048]]

    passed, worst = 0, 0.0
    for case in cases:
        gap = biggest_gap(*case)
        if gap < LIMIT:  # False when gap is NaN, so NaN counts as a failure
            passed += 1
            worst = max(worst, gap)
        else:
            print("FAIL  jobs={} W={} D={} size={}".format(*case), f" gap={gap:.4f}")
    print(f"{passed} of {len(cases)} passed, biggest passing gap {worst:.4f}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
