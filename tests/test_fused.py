"""Compares the fused kernels with the PyTorch operations they replace. Needs a GPU."""
import sys

import torch
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from runtime.engine import rotate
from runtime.fused import prepare, rms_norm
from runtime.kv_cache import PagedKVCache


def relative(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def main(device="cuda"):
    torch.manual_seed(0)
    worst = 0.0
    for rows, N in ((1, 64), (3, 100), (32, 896), (8, 2048)):
        norm = LlamaRMSNorm(N, eps=1e-6).to(device)
        norm.weight.data = torch.randn(N, device=device).half()
        x = (torch.randn(rows, N, device=device) * 5).half()
        want = norm.weight.float() * x.float() / (x.float().pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
        worst = max(worst, relative(rms_norm(x, norm.weight.data, 1e-6), want))
    assert worst < 1e-3, f"rms_norm is off by {worst}"

    for rows, H, KVH, D, P in ((1, 1, 1, 32, 1), (5, 14, 2, 64, 16), (32, 32, 4, 64, 16), (3, 8, 8, 128, 4)):
        ours, theirs = (PagedKVCache(1, 40, KVH, D, P, device) for _ in range(2))
        pages = torch.randperm(40, device=device)[:rows]
        slots = torch.randint(0, P, (rows,), device=device)
        qkv = torch.randn(rows, (H + 2 * KVH) * D, device=device).half()
        angle = torch.rand(rows, D // 2, device=device) * 6
        q = prepare(qkv, angle.cos(), angle.sin(), pages.int(), slots.int(), ours.k[0], ours.v[0], H)
        a, k, v = qkv.view(rows, -1, D).split([H, KVH, KVH], dim=1)
        theirs.write(0, pages, slots, rotate(k, angle.cos(), angle.sin()), v)
        for got, want in ((q, rotate(a, angle.cos(), angle.sin())), (ours.k, theirs.k), (ours.v, theirs.v)):
            gap = relative(got, want)
            assert gap < 1e-3, f"prepare is off by {gap} for {(rows, H, KVH, D, P)}"
            worst = max(worst, gap)
    print(f"fused kernels: all checks passed, worst relative error {worst:.1e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
