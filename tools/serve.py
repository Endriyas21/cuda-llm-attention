"""Random requests on a real model, with too few pages and with enough.

    python -m tools.serve --model Qwen/Qwen2.5-0.5B --jit

Both runs get the same requests at the same steps. The first has enough pages for all, the
second only a part. Shows how often requests are preempted, what that costs, and how many
requests get the same tokens. In fp16 not all can: a preempted request computes its keys and
values again in one pass, which rounds differently, and one different token changes the rest.
"""
import argparse
import json
import os
import random
import time

import torch
from transformers import AutoTokenizer

from runtime.engine import Engine
from runtime.server import ModelBackend, Server, State
from tools.check_model import STARTS, TOPICS, load


def workload(tokenizer, count, seed):
    """(step it arrives, prompt, new tokens, tokens after which it is cancelled or None)."""
    rng = random.Random(seed)
    text = " ".join(s.format(t) for t in TOPICS for s in STARTS)
    ids = tokenizer(text).input_ids
    requests, step = [], 0
    for _ in range(count):
        step += rng.randint(0, 4)
        n = int(16 * 64 ** rng.random())  # 16 to 1,024 tokens
        start = rng.randrange(len(ids) - n)
        cancel = rng.randint(1, 60) if rng.random() < 0.1 else None
        requests.append((step, ids[start:start + n], rng.randint(16, 192), cancel))
    return requests


def serve(engine, plans, batch):
    server = Server(ModelBackend(engine), max_batch=batch, debug=True)
    todo, live, done, step, most = list(plans), [], [], 0, 0
    torch.cuda.synchronize()
    begin = time.perf_counter()
    while todo or server.waiting or server.running:
        while todo and todo[0][0] <= step:
            _, prompt, new_tokens, cancel = todo.pop(0)
            r = server.submit(prompt, new_tokens)
            done.append(r)
            if cancel:
                live.append((r, cancel))
        server.step()
        for r, cancel in live:
            if len(r.output) >= cancel:
                server.cancel(r)
        most = max(most, server.pages.num_pages - len(server.pages.free_pages))
        step += 1
    seconds = time.perf_counter() - begin
    if server.failure:
        raise SystemExit(server.failure)
    assert not server.pages.pages, "pages were not given back"
    return {"requests": done, "seconds": seconds, "steps": step, "preemptions": server.preemptions,
            "most_pages": most, "tokens": sum(len(r.output) for r in done)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--share", type=float, default=0.4, help="pages in the second run, of what the first used")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jit", action="store_true")
    args = parser.parse_args()
    run = {}
    if args.jit:
        from runtime import jit
        run["run"] = jit.run
    plans = workload(AutoTokenizer.from_pretrained(args.model), args.requests, args.seed)
    model = load(args.model, torch.half)
    engine = Engine(model, **run)
    serve(engine, plans[:20], args.batch)  # warm up
    enough = serve(engine, plans, args.batch)
    del engine
    longest = max(-(-(len(p) + n) // 16) for _, p, n, _ in plans)
    few = Engine(model, num_pages=max(longest, int(enough["most_pages"] * args.share)), **run)
    tight = serve(few, plans, args.batch)

    print(f"{args.model}, {args.requests} requests, batch up to {args.batch}, {torch.cuda.get_device_name()}")
    print(f"  {'':24s} {'enough pages':>13s} {'few pages':>10s}")
    rows = [("most pages in use", "most_pages", "d"), ("preemptions", "preemptions", "d"),
            ("steps", "steps", "d"), ("tokens made", "tokens", "d"), ("seconds", "seconds", ".1f")]
    for name, key, form in rows:
        print(f"  {name:24s} {enough[key]:13{form}} {tight[key]:10{form}}")
    print(f"  {'tokens per second':24s} {enough['tokens'] / enough['seconds']:13.0f} {tight['tokens'] / tight['seconds']:10.0f}")
    same = {True: [0, 0], False: [0, 0]}
    for a, b in zip(enough["requests"], tight["requests"], strict=True):
        if a.state is b.state is State.FINISHED:
            same[b.preemptions > 0][0] += a.output == b.output
            same[b.preemptions > 0][1] += 1
    print(f"  same tokens in both runs: {same[False][0]} of {same[False][1]} requests without a "
          f"preemption, {same[True][0]} of {same[True][1]} with one")
    print("  the rules held after every step, and every page came back")
    os.makedirs("results", exist_ok=True)
    path = f"results/serve_{args.model.split('/')[-1]}.json"
    with open(path, "w") as f:
        json.dump({"model": args.model, "gpu": torch.cuda.get_device_name(), "same": {str(k): v for k, v in same.items()},
                   **{n: {k: v for k, v in r.items() if k != "requests"}
                      for n, r in (("enough", enough), ("few", tight))}}, f, indent=2)
    print("saved", path)


if __name__ == "__main__":
    main()
