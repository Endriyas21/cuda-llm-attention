"""Shows where the time of one decode step goes.

    python -m tools.profile_step --model Qwen/Qwen2.5-0.5B --jit

  1. Step time at several batch sizes. Fixed costs do not grow with the batch.
  2. GPU busy time: how long the GPU really worked during a step.
  3. Python time of each part: how long Python took to start its GPU work.
"""
import argparse
import json
import os
import statistics
import tempfile
import time
from collections import defaultdict

import torch
from transformers import AutoTokenizer

from runtime import engine as engine_module
from runtime.engine import Engine
from tools.check_model import STARTS, TOPICS, load

GPU_WORK = ("kernel", "gpu_memcpy", "gpu_memset")


def wait():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def gpu_summary(events):
    """Busy time in ms, number of GPU tasks, and time per task name, from a trace."""
    spans, names = [], defaultdict(lambda: [0.0, 0])
    for e in events:
        if e.get("ph") == "X" and e.get("cat") in GPU_WORK:
            spans.append((e["ts"], e["ts"] + e["dur"]))
            names[e["name"]][0] += e["dur"] / 1000
            names[e["name"]][1] += 1
    busy, end = 0.0, float("-inf")
    for start, stop in sorted(spans):  # count overlapping tasks only once
        busy += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return busy / 1000, len(spans), dict(names)


class Session:
    """A batch of requests that is ready to decode."""

    def __init__(self, engine, prompts):
        self.engine, self.rids = engine, list(range(len(prompts)))
        last = torch.stack([engine.prefill(r, p) for r, p in zip(self.rids, prompts)])
        self.tokens = last.argmax(-1)

    def step(self):
        self.tokens = self.engine.step(self.rids, self.tokens).argmax(-1)

    def close(self):
        for rid in self.rids:
            self.engine.cache.release(rid)


def step_times(session, steps):
    """Median ms per step, and median ms until Python has started all the work."""
    total, python = [], []
    for _ in range(steps):
        wait()
        begin = time.perf_counter()
        session.step()
        python.append((time.perf_counter() - begin) * 1000)
        wait()
        total.append((time.perf_counter() - begin) * 1000)
    return statistics.median(total), statistics.median(python)


def python_parts(engine, session, steps):
    """Python ms per step for each part, timed without waiting for the GPU."""
    spent, undo = defaultdict(float), []

    def timed(name, fn):
        def run(*args, **kwargs):
            begin = time.perf_counter()
            out = fn(*args, **kwargs)
            spent[name] += (time.perf_counter() - begin) * 1000
            return out
        return run

    def wrap(name, owner, attribute):
        old = getattr(owner, attribute)
        setattr(owner, attribute, timed(name, old))
        undo.append((owner, attribute, old))

    wrap("page table", engine.cache, "table")
    wrap("scheduler plan", engine_module, "make_plan")
    wrap("rotary", engine_module, "rotate")
    wrap("cache write", engine.cache, "write")
    wrap("norms", engine_module, "rms_norm")
    wrap("rotary and cache write kernel", engine_module, "prepare")
    wrap("rotary angles", engine, "angles")
    wrap("decode attention", engine, "attention")
    for layer in engine.model.model.layers:
        wrap("norms", layer.input_layernorm, "forward")
        wrap("norms", layer.post_attention_layernorm, "forward")
        wrap("mlp", layer.mlp, "forward")
        for part in ("q_proj", "k_proj", "v_proj", "o_proj"):
            wrap("q, k, v, o projections", getattr(layer.self_attn, part), "forward")
    wait()
    begin = time.perf_counter()
    try:
        for _ in range(steps):
            session.step()
        whole = (time.perf_counter() - begin) * 1000
    finally:
        for owner, attribute, old in reversed(undo):
            setattr(owner, attribute, old)
    parts = {name: ms / steps for name, ms in spent.items()}
    parts["everything else"] = whole / steps - sum(parts.values())
    return dict(sorted(parts.items(), key=lambda x: -x[1]))


def gpu_trace(session, steps):
    """Record every GPU task for a few steps with the PyTorch profiler."""
    kinds = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        kinds.append(torch.profiler.ProfilerActivity.CUDA)
    wait()
    with torch.profiler.profile(activities=kinds) as prof:
        for _ in range(steps):
            session.step()
        wait()
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "trace.json")
        prof.export_chrome_trace(path)
        with open(path) as f:
            return json.load(f)["traceEvents"]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--jit", action="store_true")
    parser.add_argument("--no-fused", action="store_true", help="use PyTorch operations instead")
    args = parser.parse_args()

    run = {}
    if args.jit:
        from runtime import jit
        run["run"] = jit.run
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    texts = [s.format(t) for t in TOPICS for s in STARTS]
    engine = Engine(load(args.model, torch.half), fused=False if args.no_fused else None, **run)
    prompts = [tokenizer(texts[i % len(texts)], return_tensors="pt").input_ids[0].to(engine.device)
               for i in range(args.batch)]
    layers = engine.config.layers
    print(f"{args.model}, {layers} layers, batch {args.batch}, fused kernels {'on' if engine.fused else 'off'}")

    print("\n1. step time by batch size")
    for batch in sorted({1, min(8, args.batch), args.batch}):
        session = Session(engine, prompts[:batch])
        step_times(session, 5)  # warm up
        total, python = step_times(session, args.steps)
        print(f"  batch {batch:3d}: {total:6.2f} ms per step, {total / layers:5.2f} ms per layer")
        session.close()

    session = Session(engine, prompts)
    step_times(session, 5)
    total, python = step_times(session, args.steps)
    # Before the trace: the profiler can slow Python down even after it has stopped.
    parts = python_parts(engine, session, args.steps)
    busy, count, names = gpu_summary(gpu_trace(session, 4))
    busy, count = busy / 4, count / 4
    print("\n2. one step")
    print(f"  whole step                          {total:6.2f} ms")
    print(f"  Python done starting the GPU work   {python:6.2f} ms")
    if count:
        print(f"  GPU busy                            {busy:6.2f} ms  ({busy / total:.0%} of the step)")
        print(f"  GPU tasks                           {count:6.0f}     ({count / layers:.1f} per layer)")
        print("\n  biggest GPU tasks, ms per step")
        for name, (ms, n) in sorted(names.items(), key=lambda x: -x[1][0])[:10]:
            print(f"    {ms / 4:6.3f}  {n // 4:4d}x  {name[:70]}")
    else:
        print("  the profiler recorded no GPU tasks")

    print("\n3. Python time per part, ms per step")
    for name, ms in parts.items():
        print(f"  {ms:6.2f}  {name}")
    session.close()


if __name__ == "__main__":
    main()
