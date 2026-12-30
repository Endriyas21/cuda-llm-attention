"""One GPU against two, plus the cost of the all-reduces between them.

    torchrun --nproc-per-node 2 -m tools.two_gpus --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --jit

1. Times an all-reduce for many sizes, in two ways: many in a row, and one at a time
   between matrix multiplies, as in a real step. In a row, one all-reduce can start while
   the last one is finishing, so that way looks cheaper than it is in a step. The fit
   time = a + bytes / b  uses the second way.
2. Times decode steps on one GPU, on two GPUs, and on two GPUs without the all-reduces.
   The last one gives wrong tokens. It is only there to time the work between them.
3. Compares  step without all-reduces + number of all-reduces * (a + bytes / b)
   with the real step on two GPUs.
"""
import argparse
import json
import os
import time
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


def reduce_between_work_ms(size, repeats=9, calls=44):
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
                parallel.all_reduce(x)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--batches", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--jit", action="store_true")
    args = parser.parse_args()
    rank, size = parallel.start()
    if size != 2:
        raise SystemExit("start this with torchrun --nproc-per-node 2")
    say = print if rank == 0 else (lambda *a, **k: None)
    run = {}
    if args.jit:
        from runtime import jit
        run["run"] = jit.run

    say(f"{args.model}, {torch.cuda.get_device_name()}\n\n1. all-reduce between the two GPUs")
    in_a_row = [reduce_ms(n) for n in SIZES]
    between = [reduce_between_work_ms(n) for n in SIZES]
    times = [ms for ms, _ in between]
    a, b = fit(SIZES, times)
    say(f"  {'KiB':>8s} {'in a row us':>12s} {'between work us':>16s} {'fit us':>9s} {'Python us':>10s}")
    for n, row, (t, python) in zip(SIZES, in_a_row, between):
        say(f"  {n // 1024:8d} {row * 1000:12.1f} {t * 1000:16.1f} {(a + n / b) * 1000:9.1f} {python * 1000:10.1f}")
    say(f"  fit: {a * 1000:.1f} us + bytes / {b / 1e6:.2f} GB/s")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    texts = [s.format(t) for t in TOPICS for s in STARTS]
    split = split_engine(args.model, rank, size, **run)
    whole = Engine(load(args.model, torch.half), **run) if rank == 0 else None
    if rank == 0:
        say(f"\n2. decode steps, median of {args.turns * 2} runs")
        say(f"  weights read per step: {weights_gb(whole):.2f} GB on one GPU, "
            f"{weights_gb(split):.2f} GB on each of two")
    hidden, layers = split.config.hidden, split.config.layers
    out = []
    for batch in args.batches:
        prompts = [tokenizer(texts[i % len(texts)], return_tensors="pt").input_ids[0].cuda()
                   for i in range(batch)]
        # The split engine picks the tokens. Every version then gets the same input.
        tokens, _ = generate(split, prompts, args.new_tokens)
        parallel.same_everywhere(tokens, "tokens")
        ms = {"one": [], "two": [], "no reduce": []}
        for turn in range(args.turns + 1):
            for name in ms:
                dist.barrier()
                if name == "one" and rank:
                    continue
                engine = whole if name == "one" else split
                split.reduce = (lambda x: x) if name == "no reduce" else parallel.all_reduce
                got = [step_ms(engine, prompts, tokens) for _ in range(2)]
                if turn:  # the first turn is a warm-up
                    ms[name] += got
        split.reduce = parallel.all_reduce
        n = batch * hidden * 2  # one fp16 hidden state per request
        each, _ = reduce_between_work_ms(n)
        if rank == 0:
            one, two, alone = (median(ms[k]) for k in ms)
            out.append({"batch": batch, "one_ms": one, "two_ms": two, "no_reduce_ms": alone,
                        "reduce_bytes": n, "reduce_ms": each,
                        "predicted_ms": alone + 2 * layers * (a + n / b), "all": ms})
    if rank == 0:
        say(f"  {'batch':>5s} {'one GPU':>9s} {'two GPUs':>9s} {'speedup':>8s} {'tokens/s':>9s} {'no reduce':>10s}")
        for r in out:
            say(f"  {r['batch']:5d} {r['one_ms']:9.2f} {r['two_ms']:9.2f} {r['one_ms'] / r['two_ms']:7.2f}x "
                f"{r['batch'] / r['two_ms'] * 1000:9.0f} {r['no_reduce_ms']:10.2f}")
        say(f"\n3. cost model: no reduce + {2 * layers} all-reduces")
        say(f"  {'batch':>5s} {'KiB each':>9s} {'us each':>8s} {'fit us':>8s} {'in step us':>11s} {'predicted':>10s} {'measured':>9s} {'error':>7s}")
        for r in out:
            say(f"  {r['batch']:5d} {r['reduce_bytes'] // 1024:9d} {r['reduce_ms'] * 1000:8.1f} "
                f"{(a + r['reduce_bytes'] / b) * 1000:8.1f} "
                f"{(r['two_ms'] - r['no_reduce_ms']) / (2 * layers) * 1000:11.1f} {r['predicted_ms']:10.2f} {r['two_ms']:9.2f} "
                f"{r['predicted_ms'] / r['two_ms'] - 1:+7.1%}")
        os.makedirs("results", exist_ok=True)
        path = f"results/two_gpus_{args.model.split('/')[-1]}.json"
        with open(path, "w") as f:
            json.dump({"model": args.model, "gpu": torch.cuda.get_device_name(), "a_ms": a,
                       "b_bytes_per_ms": b, "sizes": SIZES, "in_a_row_ms": in_a_row, "times_ms": times,
                       "steps": out}, f, indent=2)
        say("saved", path)
    parallel.stop()


if __name__ == "__main__":
    main()
