"""Runs many requests at once and stays consistent when something goes wrong.

Requests start in the order they arrive and join the batch as soon as there is room.
If the pages run out, the request that started last is preempted: it gives back all its
pages and waits at the front of the queue. Later it starts again, with the tokens it
already made added to its prompt. The oldest request is never preempted, so the server
always makes progress.
"""
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import torch


class State(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    CANCELLED = "cancelled"
    REJECTED = "rejected"  # never started, because the request itself is wrong
    FAILED = "failed"


class Code(Enum):
    EMPTY_PROMPT = "the prompt is empty"
    BAD_TOKEN = "a token id is outside the vocabulary"
    BAD_LENGTH = "new_tokens must be at least 1"
    TOO_LONG = "the request can never fit"
    QUEUE_FULL = "too many requests are waiting"
    BAD_OUTPUT = "the model put out NaN or infinity"
    ENGINE_FAILED = "the engine failed"


@dataclass(eq=False)
class Request:
    id: int
    prompt: list
    new_tokens: int
    stop: int = None  # token that ends the request early
    state: State = State.WAITING
    error: Code = None
    message: str = ""
    output: list = field(default_factory=list)
    preemptions: int = 0


class ModelBackend:
    """Connects the server to an Engine. Every call returns one token per request,
    or None where the model put out NaN or infinity."""

    def __init__(self, engine):
        self.engine, self.pages = engine, engine.cache
        config = engine.model.config
        self.vocab, self.max_length = config.vocab_size, config.max_position_embeddings

    @staticmethod
    def pick(logits):
        best, tokens = logits.max(-1)  # NaN anywhere in a row makes its max NaN
        tokens = torch.where(best.isfinite(), tokens, -1).tolist()
        return [None if t < 0 else t for t in tokens]

    @torch.no_grad()
    def prefill(self, rid, tokens):
        tokens = torch.tensor(tokens, device=self.engine.device)
        return self.pick(self.engine.prefill(rid, tokens)[None])[0]

    @torch.no_grad()
    def decode(self, rids, tokens):
        return self.pick(self.engine.step(rids, torch.tensor(tokens, device=self.engine.device)))


class Server:
    def __init__(self, backend, max_batch=32, max_waiting=1000, debug=False):
        """debug: check all the page and queue rules after every change."""
        self.backend, self.pages = backend, backend.pages
        self.max_batch, self.max_waiting, self.debug = max_batch, max_waiting, debug
        self.waiting, self.running = deque(), []  # running is in the order of starting
        self.failure = None  # why the engine died
        self.next_id = 0
        self.preemptions = 0

    # What callers use

    def submit(self, prompt, new_tokens, stop=None):
        """Always returns a Request. If it cannot run, its state is REJECTED."""
        r = Request(self.next_id, list(prompt), new_tokens, stop)
        self.next_id += 1
        error = self._problem(r)
        if error:
            self._end(r, State.REJECTED, error, self.failure or error.value)
        else:
            self.waiting.append(r)
        return r

    def cancel(self, r):
        """Stops a request and frees its pages now. False if it had already ended."""
        if r.state not in (State.WAITING, State.RUNNING):
            return False
        self._end(r, State.CANCELLED)
        self._check()
        return True

    def step(self):
        """Starts what fits, then makes one token for every running request.

        Returns True while there is work left. If the engine fails, every request that
        has not ended gets the state FAILED, and the server takes no new ones.
        """
        try:
            self._start_waiting()
            self._decode()
        except Exception as error:  # after a failed launch, nothing on the GPU can be trusted
            self.failure = f"{type(error).__name__}: {error}"
            for r in self.running + list(self.waiting):
                self._end(r, State.FAILED, Code.ENGINE_FAILED, self.failure)
        self._check()
        return bool(self.waiting or self.running)

    # The parts

    def _problem(self, r):
        if self.failure:
            return Code.ENGINE_FAILED
        if not r.prompt:
            return Code.EMPTY_PROMPT
        if r.new_tokens < 1:
            return Code.BAD_LENGTH
        if min(r.prompt) < 0 or max(r.prompt) >= self.backend.vocab:
            return Code.BAD_TOKEN
        stored = len(r.prompt) + r.new_tokens - 1  # the last token is never stored
        if stored > self.backend.max_length or self.pages.needed(stored) > self.pages.num_pages:
            return Code.TOO_LONG
        if len(self.waiting) >= self.max_waiting:
            return Code.QUEUE_FULL
        return None

    def _end(self, r, state, error=None, message=""):
        if r.state is State.RUNNING:
            self.running.remove(r)
        elif r in self.waiting:
            self.waiting.remove(r)
        if r.id in self.pages.pages:
            self.pages.release(r.id)
        r.state, r.error, r.message = state, error, message

    def _growth(self):
        """How many new pages the running requests need for their next token."""
        return sum(self.pages.is_full(r.id) for r in self.running)

    def _start_waiting(self):
        while self.waiting and len(self.running) < self.max_batch:
            r = self.waiting[0]
            tokens = r.prompt + r.output
            need = self.pages.needed(len(tokens))
            if self.running:
                # Leave room for everyone's next token. Otherwise the new request
                # would be preempted right after its prefill.
                need = self.pages.needed(len(tokens) + 1) + self._growth()
            if need > len(self.pages.free_pages):
                break  # keep the order: nobody overtakes the first in line
            self.waiting.popleft()
            self.running.append(r)
            r.state = State.RUNNING
            self._accept(r, self.backend.prefill(r.id, tokens))

    def _decode(self):
        while self._growth() > len(self.pages.free_pages):
            self._preempt(self.running[-1])
        if self.running:
            batch = list(self.running)
            tokens = self.backend.decode([r.id for r in batch], [r.output[-1] for r in batch])
            for r, token in zip(batch, tokens, strict=True):
                self._accept(r, token)

    def _preempt(self, r):
        self.running.remove(r)
        self.pages.release(r.id)
        self.waiting.appendleft(r)
        r.state = State.WAITING
        r.preemptions += 1
        self.preemptions += 1

    def _accept(self, r, token):
        if token is None:
            self._end(r, State.FAILED, Code.BAD_OUTPUT, Code.BAD_OUTPUT.value)
            return
        r.output.append(token)
        if len(r.output) == r.new_tokens or token == r.stop:
            self._end(r, State.FINISHED)

    def _check(self):
        if self.debug:
            self.check()

    def check(self):
        """The rules that must hold between steps. Raises AssertionError if one is broken."""
        self.pages.check()
        assert self.pages.pages.keys() == {r.id for r in self.running}, "wrong owners of pages"
        assert all(r.state is State.RUNNING for r in self.running), "wrong state in running"
        assert all(r.state is State.WAITING for r in self.waiting), "wrong state in waiting"
        order = [r.id for r in self.running] + [r.id for r in self.waiting]
        assert order == sorted(order), "a request overtook an older one"
        assert len(self.running) <= self.max_batch, "the batch is too big"
        for r in self.running:
            stored = len(r.prompt) + len(r.output) - 1
            assert self.pages.lengths[r.id] == stored, f"request {r.id} has the wrong length"
