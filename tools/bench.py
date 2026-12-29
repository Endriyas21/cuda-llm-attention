"""Measures every version on the same inputs.

    python -m tools.bench                peak bandwidth looked up by GPU name
    python -m tools.bench --peak-gbs 1555      or given by you

Each number is the median of 100 runs after 20 warm-up runs.
"""
import argparse
import json
import statistics
import time

import torch
import torch.nn.functional as F

from runtime import jit
from runtime.attention import attention
from runtime.decode import decode
from runtime.scheduler import make_plan
from runtime.triton_decode import triton_decode

PEAK_GBS = {"Tesla T4": 320, "NVIDIA A100-SXM4-40GB": 1555,
            "NVIDIA A100-SXM4-80GB": 2039, "NVIDIA A100 80GB PCIe": 1935}
P = 16  # page size


def median_ms(fn, warmup=20, runs=100):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        torch.cuda.synchronize()  # wait for earlier work
        begin = time.perf_counter()
        fn()
        torch.cuda.synchronize()  # wait for this run to finish
        times.append((time.perf_counter() - begin) * 1000)
    return statistics.median(times)


def make_inputs(lengths, kv_heads, G, D):
    """Random pages in shuffled order. Same table format as PagedKVCache."""
    counts = [-(-n // P) for n in lengths]
    total = sum(counts)
    K = torch.randn(total, kv_heads, P, D, device="cuda", dtype=torch.half)
    V = torch.randn(total, kv_heads, P, D, device="cuda", dtype=torch.half)
    q = torch.randn(len(lengths), kv_heads * G, D, device="cuda", dtype=torch.half)
    page_ids = torch.randperm(total, device="cuda").int()
    page_starts = torch.tensor([0] + counts, device="cuda").cumsum(0).int()
    return q, K, V, page_ids, page_starts


def pad(x, lengths, page_ids, page_starts):
    """Copy pages into (requests, kv_heads, longest, D), with zeros as padding."""
    out = torch.zeros(len(lengths), x.shape[1], max(lengths), x.shape[3],
                      device="cuda", dtype=x.dtype)
    for r, n in enumerate(lengths):
        rows = x[page_ids[page_starts[r]:page_starts[r + 1]].long()]
        out[r, :, :n] = rows.transpose(0, 1).flatten(1, 2)[:, :n]
    return out


def flashinfer_fn(q, K, V, page_ids, page_starts, lengths, kv_heads, G, D):
    """FlashInfer's kernel on the same pages, or None if it can't be used here."""
    try:
        import flashinfer
        work = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(work, "HND")
        last = torch.tensor([(n - 1) % P + 1 for n in lengths], dtype=torch.int32, device="cuda")
        wrapper.plan(page_starts, page_ids, last, kv_heads * G, kv_heads, D, P,
                     data_type=torch.half)
        wrapper.run(q, (K, V))
        return lambda: wrapper.run(q, (K, V))
    except Exception as problem:
        print(f"skipping FlashInfer: {type(problem).__name__}: {problem}")
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=32)
    parser.add_argument("--group", type=int, default=1, help="query heads per KV head")
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--peak-gbs", type=float)
    args = parser.parse_args()
    R, KVH, G, D = args.requests, args.kv_heads, args.group, args.head_dim
    gpu = torch.cuda.get_device_name()
    peak = args.peak_gbs or PEAK_GBS.get(gpu)
    results = {"gpu": gpu, "requests": R, "kv_heads": KVH, "group": G, "head_dim": D}
    print(gpu, "| peak bandwidth:", f"{peak} GB/s" if peak else "unknown, pass --peak-gbs")
    torch.manual_seed(0)

    def show(section, name, ms, tokens):
        gbs = 2 * tokens * KVH * D * 2 / (ms / 1000) / 1e9  # K and V, 2 bytes each
        share = f"{gbs / peak:6.1%} of peak" if peak else ""
        print(f"  {name:22s} {ms:8.3f} ms  {gbs:7.0f} GB/s  {share}")
        results[f"{section}/{name}"] = {"ms": ms, "gbs": gbs}

    print("\n1. every request has 2048 tokens")
    lengths = [2048] * R
    inputs = make_inputs(lengths, KVH, G, D)
    plan = make_plan(lengths, KVH, P)
    if G == 1:
        q, K, V, ids, starts = inputs
        flat = [pad(x, lengths, ids, starts).flatten(0, 1) for x in (K, V)]
        flat_q = q.flatten(0, 1)
        show("equal", "first version", median_ms(lambda: attention(flat_q, *flat)), sum(lengths))
        del flat
    show("equal", "generic", median_ms(lambda: decode(*inputs, plan)), sum(lengths))
    show("equal", "jit", median_ms(lambda: decode(*inputs, plan, run=jit.run)), sum(lengths))
    del inputs

    print("\n2. mixed lengths, 128 to 2048 tokens")
    lengths = [int(x) for x in torch.linspace(128, 2048, R)]
    inputs = make_inputs(lengths, KVH, G, D)
    q, K, V, ids, starts = inputs
    plan, whole = make_plan(lengths, KVH, P), make_plan(lengths, KVH, P, split=False)
    print(f"  the scheduler made {plan.num_chunks} chunks from {R} requests")
    tokens = sum(lengths)

    pk, pv = (pad(x, lengths, ids, starts).repeat_interleave(G, dim=1) for x in (K, V))
    mask = torch.arange(max(lengths), device="cuda") < torch.tensor(lengths, device="cuda")[:, None]
    mask = mask[:, None, None, :]
    padded = lambda: F.scaled_dot_product_attention(q[:, :, None], pk, pv, attn_mask=mask)
    want = padded()[:, :, 0].float()
    show("mixed", "padded PyTorch", median_ms(padded), tokens)
    del pk, pv

    versions = {
        "generic, not split": lambda: decode(*inputs, whole),
        "generic": lambda: decode(*inputs, plan),
        "jit, not split": lambda: decode(*inputs, whole, run=jit.run),
        "jit": lambda: decode(*inputs, plan, run=jit.run),
        "triton": lambda: triton_decode(*inputs, plan),
    }
    fi = flashinfer_fn(*inputs, lengths, KVH, G, D)
    if fi:
        versions["flashinfer"] = fi
    for name, fn in versions.items():
        gap = (fn().float() - want).abs().max().item()
        if gap > 0.02:
            print(f"  WARNING: {name} differs from PyTorch by {gap:.4f}")
        show("mixed", name, median_ms(fn), tokens)

    ms = {k.split("/")[1]: v["ms"] for k, v in results.items() if k.startswith("mixed/")}
    print("\n3. speed of the jit version compared with the others (above 1 means jit is faster)")
    for name in ms:
        if name != "jit":
            print(f"  vs {name:22s} {ms[name] / ms['jit']:.2f}x")

    path = f"results/bench_{gpu}_r{R}_k{KVH}_g{G}_d{D}.json".replace(" ", "_")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved", path)


if __name__ == "__main__":
    main()
