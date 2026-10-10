"""Compares the kernel with PyTorch's attention on 60 input sizes."""
import sys

import torch
import torch.nn.functional as F

from attention import attention

LIMIT = 0.005  # the biggest gap we accept (fp16 rounds, so it is never 0)


def main():
    torch.manual_seed(0)
    passed, total, worst = 0, 0, 0.0
    for jobs in [1, 8, 32, 128]:
        for W in [1, 5, 100, 1000, 2048]:
            for D in [32, 64, 128]:
                q = torch.randn(jobs, D).half().cuda()
                K = torch.randn(jobs, W, D).half().cuda()
                V = torch.randn(jobs, W, D).half().cuda()

                mine = attention(q, K, V).float()
                theirs = F.scaled_dot_product_attention(
                    q.float()[:, None, :], K.float(), V.float())[:, 0, :]
                gap = (mine - theirs).abs().max().item()

                total += 1
                worst = max(worst, gap)
                if gap < LIMIT:
                    passed += 1
                else:
                    print(f"FAIL  jobs={jobs} W={W} D={D}  gap={gap:.4f}")
    print(f"{passed} of {total} passed, biggest gap {worst:.4f}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
