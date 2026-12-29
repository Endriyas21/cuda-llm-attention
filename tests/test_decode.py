"""Compares every version of the decode kernel with PyTorch.

    python -m tests.test_decode      generic kernel
    python -m tests.test_decode --all      also JIT and Triton
"""
import random
import sys

import torch

from runtime.decode import decode
from runtime.kv_cache import PagedKVCache
from runtime.scheduler import make_plan

LIMIT = 0.01  # the biggest gap we accept (inputs and outputs are fp16)


def make_case(lengths, kv_heads, G, D, P, device="cuda", size=1.0):
    """Random queries and a paged cache with the pages in a mixed-up order.

    size multiplies the queries and keys, to get bigger scores.
    """
    num_pages = sum(-(-n // P) for n in lengths)
    cache = PagedKVCache(1, num_pages, kv_heads, D, P, device)
    random.shuffle(cache.free_pages)
    keys, values = [], []
    for rid, n in enumerate(lengths):
        cache.reserve(rid, n)
        k = (torch.randn(n, kv_heads, D, device=device) * size).half()
        v = torch.randn(n, kv_heads, D, device=device).half()
        cache.write(0, *cache.locate(rid, 0, n), k, v)
        keys.append(k)
        values.append(v)
    q = (torch.randn(len(lengths), kv_heads * G, D, device=device) * size).half()
    return cache, keys, values, q


def reference(keys, values, q, G):
    """Plain fp32 attention, one request at a time."""
    rows = []
    for r, (k, v) in enumerate(zip(keys, values)):
        k = k.float().repeat_interleave(G, dim=1)
        v = v.float().repeat_interleave(G, dim=1)
        score = (k * q[r].float()).sum(-1) / q.shape[-1] ** 0.5  # (tokens, heads)
        rows.append((score.softmax(0)[:, :, None] * v).sum(0))
    return torch.stack(rows)


def run_cases(name, fn, device="cuda", page_sizes=(1, 16)):
    random.seed(0)
    torch.manual_seed(0)
    passed, total, worst = 0, 0, 0.0
    for lengths in ([1], [300], [5, 17, 1000], [2048, 128, 700, 1, 256]):
        for kv_heads, G in ((1, 1), (2, 7), (4, 2)):
            for D in (32, 64, 128):
                for P in page_sizes:
                    for split in (True, False):
                        cache, keys, values, q = make_case(lengths, kv_heads, G, D, P, device)
                        plan = make_plan(lengths, kv_heads, P, device, split)
                        table = cache.table(range(len(lengths)))
                        got = fn(q, cache.k[0], cache.v[0], *table, plan)
                        gap = (got.float() - reference(keys, values, q, G)).abs().max().item()
                        total += 1
                        worst = max(worst, gap)
                        if gap < LIMIT:
                            passed += 1
                        else:
                            print(f"FAIL {name} lengths={lengths} kv_heads={kv_heads} "
                                  f"G={G} D={D} P={P} split={split} gap={gap:.4f}")
    # Scores in the hundreds, where a plain exp() would overflow.
    for split in (True, False):
        lengths, P = [2048, 300], page_sizes[-1]
        cache, keys, values, q = make_case(lengths, 2, 4, 64, P, device, size=10.0)
        plan = make_plan(lengths, 2, P, device, split)
        got = fn(q, cache.k[0], cache.v[0], *cache.table(range(2)), plan)
        gap = (got.float() - reference(keys, values, q, 4)).abs().max().item()
        total += 1
        if gap < LIMIT:
            passed += 1
            worst = max(worst, gap)
        else:
            print(f"FAIL {name} large scores, split={split} gap={gap:.4f}")
    print(f"{name}: {passed} of {total} passed, biggest gap {worst:.4f}")
    return passed == total


def main():
    ok = run_cases("generic", decode)
    if "--all" in sys.argv:
        from runtime import jit
        from runtime.triton_decode import triton_decode
        ok &= run_cases("jit", lambda *a: decode(*a, run=jit.run))
        ok &= run_cases("triton", triton_decode, page_sizes=(16,))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
