"""Runs a Hugging Face Qwen2 or Llama model with our KV cache and decode kernel.

The weights, norms and MLPs come from the Hugging Face model. The rotary
embedding, KV cache, layer loop and decode attention are ours.
"""
import time

import torch
import torch.nn.functional as F

from runtime.config import ModelConfig
from runtime.decode import decode, generic
from runtime.kv_cache import PagedKVCache
from runtime.scheduler import make_plan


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
    def __init__(self, hf_model, num_pages=4096, page_size=16, run=generic,
                 attention=decode, kv_dtype=torch.half):
        """attention: runtime.decode.decode, or reference_decode for tests on a CPU."""
        self.model, self.run, self.attention = hf_model, run, attention
        self.config = c = ModelConfig.from_hf(hf_model.config)
        self.device = hf_model.lm_head.weight.device
        self.cache = PagedKVCache(c.layers, num_pages, c.kv_heads, c.head_dim,
                                  page_size, self.device, kv_dtype)

    def forward(self, tokens, positions, pages, slots, attend, record=None):
        """tokens: (n,). attend(layer, q, k, v) returns (n, heads, D).

        If record is a dict, it collects what each part of the model puts out.
        """
        def note(name, x):
            if record is not None:
                record.setdefault(name, []).append(x.detach())
            return x

        c, body = self.config, self.model.model
        x = note("embedding", body.embed_tokens(tokens))
        for i, layer in enumerate(body.layers):
            y = note(f"{i}.input_norm", layer.input_layernorm(x))
            attn = layer.self_attn
            q = attn.q_proj(y).view(-1, c.heads, c.head_dim)
            k = attn.k_proj(y).view(-1, c.kv_heads, c.head_dim)
            v = attn.v_proj(y).view(-1, c.kv_heads, c.head_dim)
            q = rotate(q, positions, c.rope_theta)
            k = rotate(k, positions, c.rope_theta)
            self.cache.write(i, pages, slots, k, v)
            y = attend(i, q, k, v).reshape(len(tokens), -1).to(x.dtype)
            x = x + note(f"{i}.attention", attn.o_proj(y))
            y = note(f"{i}.mlp_norm", layer.post_attention_layernorm(x))
            x = note(f"{i}.output", x + note(f"{i}.mlp", layer.mlp(y)))
        return note("logits", self.model.lm_head(note("final_norm", body.norm(x))))

    def prefill(self, rid, tokens):
        """Process a whole prompt with PyTorch attention. Returns the last logits."""
        n = len(tokens)
        self.cache.reserve(rid, n)
        pages, slots = self.cache.locate(rid, 0, n)
        group = self.config.heads // self.config.kv_heads

        def attend(layer, q, k, v):
            k = k.repeat_interleave(group, dim=1)
            v = v.repeat_interleave(group, dim=1)
            q, k, v = (t.transpose(0, 1)[None] for t in (q, k, v))
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)[0].transpose(0, 1)

        positions = torch.arange(n, device=self.device)
        return self.forward(tokens, positions, pages, slots, attend)[-1]

    def step(self, rids, tokens, record=None):
        """One new token for every request, with our kernel. Returns (requests, vocab)."""
        cache = self.cache
        starts = [cache.reserve(rid, 1) for rid in rids]
        P = cache.page_size
        pages = torch.tensor([cache.pages[rid][s // P] for rid, s in zip(rids, starts)],
                             device=self.device)
        slots = torch.tensor([s % P for s in starts], device=self.device)
        page_ids, page_starts = cache.table(rids)
        plan = make_plan([s + 1 for s in starts], self.config.kv_heads, P, self.device)

        def attend(layer, q, k, v):
            return self.attention(q.to(cache.k.dtype), cache.k[layer], cache.v[layer],
                                  page_ids, page_starts, plan, self.run)

        positions = torch.tensor(starts, device=self.device)
        return self.forward(tokens, positions, pages, slots, attend, record)


@torch.no_grad()
def generate(engine, prompts, new_tokens, follow=None):
    """Greedy tokens, (requests, new_tokens), plus seconds spent in decode steps.

    With follow, the next input always comes from follow. Then one different
    choice cannot change every token after it, and each step is compared fairly.
    """
    def wait():
        if engine.device.type == "cuda":
            torch.cuda.synchronize()

    rids = list(range(len(prompts)))
    last = torch.stack([engine.prefill(r, ids) for r, ids in zip(rids, prompts)])
    picks = [last.argmax(-1)]
    wait()
    begin = time.perf_counter()
    for n in range(new_tokens - 1):
        inputs = picks[-1] if follow is None else follow[:, n]
        picks.append(engine.step(rids, inputs).argmax(-1))
    wait()
    seconds = time.perf_counter() - begin
    for rid in rids:
        engine.cache.release(rid)
    return torch.stack(picks, dim=1), seconds
