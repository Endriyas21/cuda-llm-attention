"""Runs the server on random workloads with faults on purpose. Needs no GPU.

    python -m tests.test_server --seeds 1000

Every seed makes its own workload: random arrivals, prompts of 1 to 2,048 tokens, a small
page pool, cancellations, wrong requests, NaN outputs, and in some seeds an engine failure.
The rules in Server.check run after every step. At the end, every finished request must
have the same tokens as when it runs alone.
"""
import argparse
import random
import sys
from collections import Counter

import numpy as np
import torch

from runtime.engine import Engine
from runtime.native import GpuError
from runtime.pages import PageAllocator
from runtime.reference import reference_decode
from runtime.server import Code, ModelBackend, Server, State
from tests.test_engine import tiny

VOCAB = 1000
WEIGHTS = np.random.default_rng(0).integers(1, 2 ** 31, 8192)


def next_token(tokens):
    """The toy model. The next token depends on every earlier token and its position."""
    return int((tokens * WEIGHTS[:len(tokens)] % 1_000_003).sum() % VOCAB)


def alone(prompt, new_tokens, stop):
    """What the toy model makes for one request, without pages or a server."""
    tokens = list(prompt)
    while True:
        tokens.append(next_token(np.array(tokens)))
        if len(tokens) == len(prompt) + new_tokens or tokens[-1] == stop:
            return tokens[len(prompt):]


class ToyBackend:
    """Keeps tokens in pages like the real cache keeps keys and values, and reads them
    back for every step. A wrong page therefore changes the output."""

    vocab, max_length = VOCAB, 4096

    def __init__(self, num_pages, page_size):
        self.pages = PageAllocator(num_pages, page_size)
        self.memory = np.full((num_pages, page_size), 777)
        self.calls = 0
        self.fail_at = None  # number of the call that fails
        self.nan_for = set()  # requests whose next output is NaN

    def run(self, rid, new):
        start = self.pages.reserve(rid, len(new))
        where = np.arange(start, start + len(new))
        P, mine = self.pages.page_size, np.array(self.pages.pages[rid])
        self.memory[mine[where // P], where % P] = new
        tokens = self.memory[mine].flatten()[:start + len(new)]
        return None if rid in self.nan_for else next_token(tokens)

    def count(self):
        self.calls += 1
        if self.calls == self.fail_at:
            raise GpuError("made-up launch failure")

    def prefill(self, rid, tokens):
        self.count()
        return self.run(rid, tokens)

    def decode(self, rids, tokens):
        out = [self.run(rid, [t]) for rid, t in zip(rids, tokens)]
        self.count()
        return out


WRONG = [([], 4, Code.EMPTY_PROMPT), ([5, VOCAB], 4, Code.BAD_TOKEN), ([-1], 4, Code.BAD_TOKEN),
         ([5], 0, Code.BAD_LENGTH), ([5] * 4000, 200, Code.TOO_LONG)]


def workload(seed, make=Server):
    """One random run. Returns what happened, for the summary."""
    rng = random.Random(seed)
    longest = rng.choice([8, 64, 512, 2048])
    page = rng.choice([1, 4, 16])
    count = rng.randint(4, 14)
    plans = [([rng.randrange(VOCAB) for _ in range(int(longest ** rng.random()))],
              rng.randint(1, 40), rng.choice([None, None, rng.randrange(VOCAB)]))
             for _ in range(count)]
    biggest = max(-(-(len(p) + n) // page) for p, n, _ in plans)
    backend = ToyBackend(int(biggest * rng.uniform(1, 2.5)), page)
    if rng.random() < 0.2:
        backend.fail_at = rng.randint(1, 60)
    server = make(backend, max_batch=rng.randint(1, 8), debug=True)

    requests, nan = [], set()
    todo = list(plans)
    steps = 0
    while todo or server.waiting or server.running:
        while todo and rng.random() < 0.5:
            requests.append(server.submit(*todo.pop()))
        if rng.random() < 0.1:
            prompt, n, code = rng.choice(WRONG)
            r = server.submit(prompt, n)
            assert r.state is State.REJECTED and r.message
            assert r.error is (Code.ENGINE_FAILED if server.failure else code)
        if requests and rng.random() < 0.05:
            r = rng.choice(requests)
            was_live = r.state in (State.WAITING, State.RUNNING)
            assert server.cancel(r) == was_live
        if server.running and rng.random() < 0.02:
            nan.add(rng.choice(server.running).id)
            backend.nan_for = nan
        server.step()
        steps += 1
        assert steps < 20_000, "the server makes no progress"

    failed = backend.fail_at is not None and backend.calls >= backend.fail_at
    assert bool(server.failure) == failed, server.failure
    assert not server.pages.pages and len(server.pages.free_pages) == server.pages.num_pages
    seen = Counter(preemptions=server.preemptions, engine_failures=int(failed))
    for r in requests:
        seen[r.state.value] += 1
        want = alone(r.prompt, r.new_tokens, r.stop)
        if r.state is State.FINISHED:
            assert r.output == want, f"request {r.id} differs after {r.preemptions} preemptions"
            seen["finished after preemption"] += r.preemptions > 0
        else:  # it may have stopped early, but what it made must be right
            assert r.output == want[:len(r.output)], f"request {r.id} has wrong tokens"
        if r.state is State.FAILED:
            assert r.error is (Code.BAD_OUTPUT if r.id in nan and not r.message.startswith("GpuError")
                               else Code.ENGINE_FAILED) and r.message
    return seen


class LosesPages(Server):
    """Bug on purpose: a cancelled request keeps its pages."""

    def cancel(self, r):
        if r.state is State.RUNNING:
            self.running.remove(r)
            r.state = State.CANCELLED
            self._check()
            return True
        return super().cancel(r)


class ForgetsTokens(Server):
    """Bug on purpose: a preempted request loses its last token."""

    def _preempt(self, r):
        super()._preempt(r)
        if len(r.output) > 1:
            r.output.pop(0)


class SharesPages(Server):
    """Bug on purpose: preemption frees one page twice."""

    def _preempt(self, r):
        page = self.pages.pages[r.id][0]
        super()._preempt(r)
        self.pages.free_pages.append(page)


def test_finds_bugs():
    for bug in (LosesPages, ForgetsTokens, SharesPages):
        for seed in range(200):
            try:
                workload(seed, bug)
            except AssertionError:
                break
        else:
            raise AssertionError(f"200 workloads did not find the bug in {bug.__name__}")
    print("bugs put in on purpose: all 3 found")


def test_real_model(family, seeds=6):
    """The same idea with a real, tiny model: preemption must not change any token."""
    model = tiny(family)

    def serve(prompts, pages, batch):
        engine = Engine(model, num_pages=pages, page_size=4, attention=reference_decode,
                        kv_dtype=torch.float)
        server = Server(ModelBackend(engine), max_batch=batch, debug=True)
        requests = [server.submit(p, 12) for p in prompts]
        while server.step():
            pass
        assert all(r.state is State.FINISHED for r in requests), server.failure
        return [r.output for r in requests], server.preemptions

    preemptions = 0
    for seed in range(seeds):
        rng = random.Random(seed)
        prompts = [[rng.randrange(300) for _ in range(rng.randint(1, 40))] for _ in range(6)]
        want = [serve([p], 64, 1)[0][0] for p in prompts]
        got, count = serve(prompts, 16, 6)
        assert got == want, f"{family}: tokens changed, seed {seed}"
        preemptions += count
    assert preemptions > 0
    print(f"{family}: same tokens as running alone, with {preemptions} preemptions")


def test_bad_output():
    """A NaN from the model ends only the request it belongs to."""
    logits = torch.randn(3, 50)
    logits[1, 7] = float("nan")
    got = ModelBackend.pick(logits)
    assert got[1] is None and got[0] == logits[0].argmax() and got[2] == logits[2].argmax()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=1000)
    parser.add_argument("--first", type=int, default=0)
    args = parser.parse_args()
    total = Counter()
    for seed in range(args.first, args.first + args.seeds):
        try:
            total += workload(seed)
        except Exception:
            print(f"failed with seed {seed}. Repeat it with: "
                  f"python -m tests.test_server --first {seed} --seeds 1")
            raise
    print(f"{args.seeds} random workloads: every rule held after every step")
    print("  " + ", ".join(f"{n} {name}" for name, n in sorted(total.items())))
    if args.seeds >= 100:
        assert all(total[k] for k in ("preemptions", "cancelled", "failed", "engine_failures",
                                      "finished after preemption")), "a case never happened"
    test_finds_bugs()
    test_bad_output()
    test_real_model("qwen2")
    test_real_model("llama")
    return 0


if __name__ == "__main__":
    sys.exit(main())
