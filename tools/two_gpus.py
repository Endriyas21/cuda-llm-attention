"""One GPU against two, plus the cost of the all-reduces between them.

    torchrun --nproc-per-node 2 -m tools.two_gpus --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --jit

1. Times an all-reduce for many sizes: many in a row, and one at a time between matrix
   multiplies. The second way is fitted with  time = a + bytes / b. Also shows how long
   Python spends in one call, through torch.distributed and through a direct NCCL call.
2. Times decode steps on one GPU, on two GPUs with each kind of call, and on two GPUs
   without the all-reduces. The last one gives wrong tokens. It is only there to time the
   work between the all-reduces.
3. Compares the step with two estimates. If the GPU always has work waiting, the Python
   time of a call is hidden, and only a + bytes / b counts. If the GPU waits for Python,
   both count.
"""
import argparse
import json
import os
import time
from functools import partial
from statistics import median

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from runtime import parallel
from runtime.engine import Engine, generate
from tools.check_model import STARTS, TOPICS, load, split_engine

SIZES = [2 ** p for p in range(10, 25, 2)]  # 1 KiB to 16 MiB


def reduce_ms(size, repeats=9, calls=20):
    """Median ms of one all-reduce of size bytes, from groups of 20 in a row."""
    x = torch.zeros(size // 2, dtype=torch.half, device="cuda")
    times = []
    for turn in range(repeats + 1):
        dist.barrier()
        torch.cuda.synchronize()
        begin = time.perf_counter()
        for _ in range(calls):
            parallel.all_reduce(x)
        torch.cuda.synchronize()
        if turn:  # the first group is a warm-up
            times.append((time.perf_counter() - begin) / calls * 1000)
    return median(times)


def reduce_between_work_ms(size, reduce_with=parallel.all_reduce, repeats=9, calls=44):
    """What one all-reduce adds when it alternates with GPU work, in ms.

    Also returns the ms Python spends inside one all_reduce call.
    """
    x = torch.zeros(size // 2, dtype=torch.half, device="cuda")
    y = torch.zeros(32, 2048, dtype=torch.half, device="cuda")
    w = torch.zeros(2048, 2048, dtype=torch.half, device="cuda")

    def loop(reduce):
        dist.barrier()
        torch.cuda.synchronize()
        begin, inside = time.perf_counter(), 0.0
        for _ in range(calls):
            for _ in range(4):
                y @ w
            if reduce:
                call = time.perf_counter()
                reduce_with(x)
                inside += time.perf_counter() - call
        torch.cuda.synchronize()
        return (time.perf_counter() - begin) / calls * 1000, inside / calls * 1000

    loop(True), loop(False)  # warm up
    runs = [(loop(True), loop(False)) for _ in range(repeats)]
    return median(a[0] - b[0] for a, b in runs), median(a[1] for a, _ in runs)


def fit(sizes, times):
    """a in ms and b in bytes per ms. Every size counts the same, in relative error."""
    t = torch.tensor(times, dtype=torch.double)
    rows = torch.stack([torch.ones_like(t), torch.tensor(sizes, dtype=torch.double)], 1) / t[:, None]
    a, slope = torch.linalg.lstsq(rows, torch.ones(len(t), 1, dtype=torch.double)).solution.flatten().tolist()
    return a, 1 / slope


def step_ms(engine, prompts, tokens):
    _, seconds = generate(engine, prompts, tokens.shape[1], follow=tokens)
    return seconds / (tokens.shape[1] - 1) * 1000


def weights_gb(engine):
    """Weights one decode step reads. The embedding table is left out: a step reads few rows."""
    parts = [engine.model.model.layers, engine.model.lm_head]
    return sum(p.numel() * p.element_size() for m in parts for p in m.parameters()) / 1e9


class Timed:
    """An all-reduce that adds up the time Python spends in it."""

    def __init__(self, reduce):
        self.reduce, self.seconds, self.calls = reduce, 0.0, 0

    def __call__(self, x):
        begin = time.perf_counter()
        self.reduce(x)
        self.seconds += time.perf_counter() - begin
        self.calls += 1
        return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--batches", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--jit", action="store_true")
    parser.add_argument("--skip-one", action="store_true", help="the model does not fit on one GPU")
    args = parser.parse_args()
    rank, size = parallel.start()
    if size != 2:
        raise SystemExit("start this with torchrun --nproc-per-node 2")
    say = partial(print, flush=True) if rank == 0 else (lambda *a, **k: None)
    run = {}
    if args.jit:
        from runtime import jit
        run["run"] = jit.run

    say(f"{args.model}, {torch.cuda.get_device_name()}\n\n1. all-reduce between the two GPUs, in us")
    in_a_row = [reduce_ms(n) for n in SIZES]
    old = [reduce_between_work_ms(n, parallel.torch_all_reduce) for n in SIZES]
    new = [reduce_between_work_ms(n) for n in SIZES]
    times = [ms for ms, _ in new]
    a, b = fit(SIZES, times)
    say(f"  {'KiB':>8s} {'in a row':>9s} {'between work':>13s} {'fit':>8s} {'Python, torch':>14s} {'Python, direct':>15s}")
    for n, row, (_, slow), (t, fast) in zip(SIZES, in_a_row, old, new):
        say(f"  {n // 1024:8d} {row * 1000:9.1f} {t * 1000:13.1f} {(a + n / b) * 1000:8.1f} "
            f"{slow * 1000:14.1f} {fast * 1000:15.1f}")
    say(f"  fit: {a * 1000:.1f} us + bytes / {b / 1e6:.2f} GB/s")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    texts = [s.format(t) for t in TOPICS for s in STARTS]
    split = split_engine(args.model, rank, size, **run)
    whole = None if rank or args.skip_one else Engine(load(args.model, torch.half), **run)
    say(f"\n2. decode steps in ms, median of {args.turns * 2} runs")
    say(f"  weights read per step: {weights_gb(split):.2f} GB on each of two GPUs"
        + (f", {weights_gb(whole):.2f} GB on one" if whole else ""))
    say(f"  {'batch':>5s} {'one GPU':>8s} {'two, torch':>11s} {'two, direct':>12s} {'no reduce':>10s} "
        f"{'speedup':>8s} {'tokens/s':>9s}")
    count = 2 * split.config.layers
    out = []
    for batch in args.batches:
        prompts = [tokenizer(texts[i % len(texts)], return_tensors="pt").input_ids[0].cuda()
                   for i in range(batch)]
        # The split engine picks the tokens. Every version then gets the same input.
        tokens, _ = generate(split, prompts, args.new_tokens)
        parallel.same_everywhere(tokens, "tokens")
        reduces = {"torch": Timed(parallel.torch_all_reduce), "direct": Timed(parallel.all_reduce),
                   "none": lambda x: x}
        ms = {"one": [], **{name: [] for name in reduces}}
        for turn in range(args.turns + 1):
            for name in ms:
                dist.barrier()
                if name == "one" and whole is None:
                    continue
                engine = whole if name == "one" else split
                split.reduce = reduces.get(name, parallel.all_reduce)
                got = [step_ms(engine, prompts, tokens) for _ in range(2)]
                if turn:  # the first turn is a warm-up
                    ms[name] += got
        split.reduce = parallel.all_reduce
        n = batch * split.config.hidden * 2  # one fp16 hidden state per request
        each, _ = reduce_between_work_ms(n)
        r = {k: median(v) if v else None for k, v in ms.items()}
        python = {k: reduces[k].seconds / reduces[k].calls * 1000 for k in ("torch", "direct")}
        out.append({"batch": batch, "median_ms": r, "all_ms": ms, "python_ms": python,
                    "reduce_bytes": n, "reduce_ms": each})
        one = f"{r['one']:8.2f}" if r["one"] else f"{'-':>8s}"
        gain = f"{r['one'] / r['direct']:7.2f}x" if r["one"] else f"{'-':>8s}"
        say(f"  {batch:5d} {one} {r['torch']:11.2f} {r['direct']:12.2f} {r['none']:10.2f} "
            f"{gain} {batch / r['direct'] * 1000:9.0f}")

    say(f"\n3. what {count} all-reduces add to a step")
    say(f"  {'batch':>5s} {'KiB':>5s} {'call':>7s} {'added us each':>14s} {'Python us':>10s} "
        f"{'Python hidden':>14s} {'Python counts':>14s} {'real step':>10s}")
    for o in out:
        r, link = o["median_ms"], a + o["reduce_bytes"] / b
        for k in ("torch", "direct"):
            low = r["none"] + count * link
            say(f"  {o['batch']:5d} {o['reduce_bytes'] // 1024:5d} {k:>7s} {(r[k] - r['none']) / count * 1000:14.1f} "
                f"{o['python_ms'][k] * 1000:10.1f} {low:14.2f} {low + count * o['python_ms'][k]:14.2f} {r[k]:10.2f}")
    if rank == 0:
        os.makedirs("results", exist_ok=True)
        path = f"results/two_gpus_{args.model.split('/')[-1]}.json"
        with open(path, "w") as f:
            json.dump({"model": args.model, "gpu": torch.cuda.get_device_name(), "a_ms": a,
                       "b_bytes_per_ms": b, "sizes": SIZES, "in_a_row_ms": in_a_row,
                       "torch": old, "direct": new, "steps": out}, f, indent=2)
        say("saved", path)
    parallel.stop()


if __name__ == "__main__":
    main()
