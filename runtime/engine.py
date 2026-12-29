"""Runs a Qwen2 model with our decode kernel and checks it against Hugging Face.

    python qwen.py --model Qwen/Qwen2.5-0.5B
"""
import argparse
import time

import torch
import torch.nn.functional as F

from decode import decode, generic
from kv_cache import PagedKVCache
from scheduler import make_plan

PROMPTS = [
    "The capital of France is",
    "Water boils at a temperature of",
    "Here is a short story about a robot who learned to paint. One morning,",
    "To make a cup of tea, first",
    "The three most common programming languages are",
    "In 1969, humans landed on the moon. This happened because",
    "A good way to learn mathematics is",
    "Dear team, I am writing to let you know that",
]


def rotate(x, positions, theta):
    """Rotary position embedding. x: (tokens, heads, D), positions: (tokens,)."""
    D = x.shape[-1]
    freq = theta ** (-torch.arange(0, D, 2, device=x.device).float() / D)
    angle = positions.float()[:, None] * freq
    cos = torch.cat([angle.cos()] * 2, dim=-1)[:, None, :]
    sin = torch.cat([angle.sin()] * 2, dim=-1)[:, None, :]
    a, b = x.float().chunk(2, dim=-1)
    return (x.float() * cos + torch.cat([-b, a], dim=-1) * sin).to(x.dtype)


class Engine:
    """Uses the weights of a Hugging Face Qwen2 model with our own attention."""

    def __init__(self, hf_model, num_pages=4096, page_size=16, run=generic):
        c = hf_model.config
        self.model, self.run = hf_model, run
        self.heads, self.kv_heads = c.num_attention_heads, c.num_key_value_heads
        self.head_dim = c.hidden_size // c.num_attention_heads
        rope = getattr(c, "rope_parameters", None) or {}
        self.theta = rope.get("rope_theta") or getattr(c, "rope_theta", 10000.0)
        self.device = hf_model.lm_head.weight.device
        self.cache = PagedKVCache(c.num_hidden_layers, num_pages, self.kv_heads,
                                  self.head_dim, page_size, self.device)

    def forward(self, tokens, positions, pages, slots, attend):
        """tokens: (n,). attend(layer, q, k, v) returns (n, heads, D)."""
        body = self.model.model
        x = body.embed_tokens(tokens)
        for i, layer in enumerate(body.layers):
            y = layer.input_layernorm(x)
            attn = layer.self_attn
            q = attn.q_proj(y).view(-1, self.heads, self.head_dim)
            k = attn.k_proj(y).view(-1, self.kv_heads, self.head_dim)
            v = attn.v_proj(y).view(-1, self.kv_heads, self.head_dim)
            q = rotate(q, positions, self.theta)
            k = rotate(k, positions, self.theta)
            self.cache.write(i, pages, slots, k, v)
            y = attend(i, q, k, v)
            x = x + attn.o_proj(y.reshape(len(tokens), -1).to(x.dtype))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.model.lm_head(body.norm(x))

    def prefill(self, rid, tokens):
        """Process a whole prompt with PyTorch attention. Returns the last logits."""
        n = len(tokens)
        self.cache.reserve(rid, n)
        pages, slots = self.cache.locate(rid, 0, n)
        group = self.heads // self.kv_heads

        def attend(layer, q, k, v):
            k = k.repeat_interleave(group, dim=1)
            v = v.repeat_interleave(group, dim=1)
            q, k, v = (t.transpose(0, 1)[None] for t in (q, k, v))
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)[0].transpose(0, 1)

        positions = torch.arange(n, device=self.device)
        return self.forward(tokens, positions, pages, slots, attend)[-1]

    def step(self, rids, tokens):
        """One new token for every request, with our kernel. Returns (requests, vocab)."""
        cache = self.cache
        starts = [cache.reserve(rid, 1) for rid in rids]
        P = cache.page_size
        pages = torch.tensor([cache.pages[rid][s // P] for rid, s in zip(rids, starts)],
                             device=self.device)
        slots = torch.tensor([s % P for s in starts], device=self.device)
        page_ids, page_starts = cache.table(rids)
        plan = make_plan([s + 1 for s in starts], self.kv_heads, P, self.device)

        def attend(layer, q, k, v):
            return decode(q.half(), cache.k[layer], cache.v[layer],
                          page_ids, page_starts, plan, self.run)

        positions = torch.tensor(starts, device=self.device)
        return self.forward(tokens, positions, pages, slots, attend)


@torch.no_grad()
def hf_tokens(model, prompts, new_tokens):
    """Greedy tokens from Hugging Face, one prompt at a time."""
    rows = []
    for ids in prompts:
        out = model.generate(ids[None], attention_mask=torch.ones_like(ids[None]),
                             max_new_tokens=new_tokens, min_new_tokens=new_tokens,
                             do_sample=False, repetition_penalty=1.0)
        rows.append(out[0, len(ids):])
    return torch.stack(rows)


@torch.no_grad()
def our_tokens(engine, prompts, new_tokens, follow=None):
    """Greedy tokens from our engine, plus seconds spent in decode steps.

    With follow, the next input always comes from follow. Then one different
    choice cannot change every token after it, and each step is compared fairly.
    """
    rids = list(range(len(prompts)))
    last = torch.stack([engine.prefill(r, ids) for r, ids in zip(rids, prompts)])
    picks = [last.argmax(-1)]
    if engine.device.type == "cuda":
        torch.cuda.synchronize()
    begin = time.perf_counter()
    for n in range(new_tokens - 1):
        inputs = picks[-1] if follow is None else follow[:, n]
        picks.append(engine.step(rids, inputs).argmax(-1))
    if engine.device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - begin
    for rid in rids:
        engine.cache.release(rid)
    return torch.stack(picks, dim=1), seconds


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--jit", action="store_true")
    args = parser.parse_args()

    run = generic
    if args.jit:
        import jit
        run = jit.run
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.half).cuda().eval()
    texts = [tokenizer(t, return_tensors="pt").input_ids[0].cuda() for t in PROMPTS]
    engine = Engine(model, run=run)

    theirs = hf_tokens(model, texts, args.new_tokens)
    ours, _ = our_tokens(engine, texts, args.new_tokens, follow=theirs)
    same = (ours == theirs).float().mean().item()
    print(f"next-token agreement with Hugging Face: {same:.2%} of {theirs.numel()} tokens")

    batch = [texts[i % len(texts)] for i in range(args.batch)]
    our_tokens(engine, batch, 8)  # warm up
    ours, seconds = our_tokens(engine, batch, args.new_tokens)
    speed = args.batch * (args.new_tokens - 1) / seconds
    print(f"decode speed: {speed:.0f} tokens/s, batch {args.batch}, {torch.cuda.get_device_name()}")
    print("example:", PROMPTS[0] + tokenizer.decode(ours[0]))


if __name__ == "__main__":
    main()
