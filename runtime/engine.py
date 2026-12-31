"""Runs a Hugging Face Qwen2 or Llama model with our KV cache and decode kernel.

The weights and MLPs come from the Hugging Face model. The rotary embedding,
KV cache, layer loop, decode attention and (in decode steps on a GPU) the norms
are ours.
"""
import time

import torch
import torch.nn.functional as F

from runtime.config import ModelConfig
from runtime.decode import decode, generic
from runtime.fused import prepare, rms_norm
from runtime.kv_cache import PagedKVCache
from runtime.scheduler import make_plan


def rotate(x, cosine, sine):
    """Rotary position embedding. x: (tokens, heads, D), cosine and sine: (tokens, D / 2)."""
    a, b = x.float().chunk(2, dim=-1)
    c, s = cosine[:, None], sine[:, None]
    return torch.cat([a * c - b * s, b * c + a * s], dim=-1).to(x.dtype)


class Engine:
    def __init__(self, hf_model, num_pages=4096, page_size=16, run=generic,
                 attention=decode, kv_dtype=torch.half, fused=None,
                 config=None, reduce=None):
        """attention: runtime.decode.decode, or reference_decode for tests on a CPU.

        fused: use the kernels in src/fused.cu for decode steps. Default: yes on a GPU.
        config, reduce: only for a model split by runtime.parallel. config describes
        this GPU's share, and reduce adds the partial results of all GPUs.
        """
        self.model, self.run, self.attention = hf_model, run, attention
        self.config = c = config or ModelConfig.from_hf(hf_model.config)
        self.reduce = reduce or (lambda x: x)
        self.device = hf_model.lm_head.weight.device
        self.fused = self.device.type == "cuda" if fused is None else fused
        self.cache = PagedKVCache(c.layers, num_pages, c.kv_heads, c.head_dim,
                                  page_size, self.device, kv_dtype)
        D = c.head_dim
        self.freq = c.rope_theta ** (-torch.arange(0, D, 2, device=self.device).float() / D)
        if self.fused:
            self.qkv = [self._join(layer.self_attn) for layer in hf_model.model.layers]

    @staticmethod
    def _join(attn):
        """One weight matrix that computes q, k and v together."""
        parts = (attn.q_proj, attn.k_proj, attn.v_proj)
        weight = torch.cat([p.weight.detach() for p in parts])
        # Let the three layers use the joined matrix, so that memory holds one copy.
        for p, rows in zip(parts, weight.split([p.weight.shape[0] for p in parts])):
            p.weight = torch.nn.Parameter(rows, requires_grad=False)
        bias = None if attn.q_proj.bias is None else torch.cat([p.bias.detach() for p in parts])
        return weight, bias

    def angles(self, positions):
        """Cosine and sine for the rotary embedding. The same for every layer."""
        angle = positions.float()[:, None] * self.freq
        return angle.cos(), angle.sin()

    def forward(self, tokens, positions, pages, slots, attend, record=None, fused=False):
        """tokens: (n,). attend(layer, q, k, v) returns (n, heads, D).

        If record is a dict, it collects what each part of the model puts out.
        With fused, k and v are already in the cache and attend gets None for them.
        """
        def note(name, x):
            if record is not None:
                record.setdefault(name, []).append(x.detach())
            return x

        def norm(module, x):
            if fused:
                return rms_norm(x, module.weight, module.variance_epsilon)
            return module(x)

        c, body = self.config, self.model.model
        cosine, sine = self.angles(positions)
        x = note("embedding", body.embed_tokens(tokens))
        for i, layer in enumerate(body.layers):
            y = note(f"{i}.input_norm", norm(layer.input_layernorm, x))
            attn = layer.self_attn
            if fused:
                q = prepare(F.linear(y, *self.qkv[i]), cosine, sine, pages, slots,
                            self.cache.k[i], self.cache.v[i], c.heads)
                k = v = None
            else:
                q = attn.q_proj(y).view(-1, c.heads, c.head_dim)
                k = attn.k_proj(y).view(-1, c.kv_heads, c.head_dim)
                v = attn.v_proj(y).view(-1, c.kv_heads, c.head_dim)
                q, k = rotate(q, cosine, sine), rotate(k, cosine, sine)
                self.cache.write(i, pages, slots, k, v)
            y = attend(i, q, k, v).reshape(len(tokens), -1).to(x.dtype)
            x = x + note(f"{i}.attention", self.reduce(attn.o_proj(y)))
            y = note(f"{i}.mlp_norm", norm(layer.post_attention_layernorm, x))
            x = note(f"{i}.output", x + note(f"{i}.mlp", self.reduce(layer.mlp(y))))
        return note("logits", self.model.lm_head(note("final_norm", norm(body.norm, x))))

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
        kind = torch.int32 if self.fused else torch.int64
        pages = torch.tensor([cache.pages[rid][s // P] for rid, s in zip(rids, starts)],
                             dtype=kind, device=self.device)
        slots = torch.tensor([s % P for s in starts], dtype=kind, device=self.device)
        page_ids, page_starts = cache.table(rids)
        plan = make_plan([s + 1 for s in starts], self.config.kv_heads, P, self.device)

        def attend(layer, q, k, v):
            return self.attention(q.to(cache.k.dtype), cache.k[layer], cache.v[layer],
                                  page_ids, page_starts, plan, self.run)

        positions = torch.tensor(starts, device=self.device)
        return self.forward(tokens, positions, pages, slots, attend, record, self.fused)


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
