"""Checks the engine and the layer checker on tiny random models. Runs on the CPU."""
import sys

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from runtime.config import ModelConfig
from runtime.engine import Engine, generate
from runtime.reference import reference_decode
from tools.layers import compare, first_failure, record_hf, record_ours

COMMON = dict(vocab_size=300, num_hidden_layers=4, intermediate_size=128,
              max_position_embeddings=256)


def tiny(family):
    """Small random models with the same head layout as the real ones."""
    torch.manual_seed(0)
    if family == "qwen2":
        return Qwen2ForCausalLM(Qwen2Config(hidden_size=448, num_attention_heads=14,
                                            num_key_value_heads=2, **COMMON)).eval()
    return LlamaForCausalLM(LlamaConfig(hidden_size=256, num_attention_heads=8, head_dim=32,
                                        num_key_value_heads=1, **COMMON)).eval()


def layer_check(model, engine, sequences):
    truth = record_hf(model.float(), sequences, last=6)
    model.half()
    floor = record_hf(model, sequences, last=6)
    ours = record_ours(engine, sequences, last=6)
    return compare(truth, floor, ours)


def test_family(family):
    model = tiny(family)
    prompts = [torch.randint(0, 300, (n,)) for n in (3, 17, 40)]
    engine = Engine(model, num_pages=64, attention=reference_decode, kv_dtype=torch.float)
    with torch.no_grad():
        want = torch.stack([model.generate(p[None], max_new_tokens=12, min_new_tokens=12,
                                           do_sample=False)[0, len(p):] for p in prompts])
    got, _ = generate(engine, prompts, 12)
    assert torch.equal(got, want), f"{family}: tokens differ from Hugging Face"
    assert len(engine.cache.free_pages) == 64

    half = Engine(model, num_pages=64, attention=reference_decode)
    rows = layer_check(model, half, prompts[1:])
    assert first_failure(rows) is None, (family, [r for r in rows if not r["ok"]][:3])
    print(f"{family}: same tokens as Hugging Face, all {len(rows)} parts within the limit")


def test_finds_bugs():
    """Break one part on purpose. The checker must name that exact part."""
    def wrong_rope(layer_to_break):
        def attention(q, K, V, ids, starts, plan, run=None):
            layer = attention.calls % 4
            attention.calls += 1
            return reference_decode(q * 1.05 if layer == layer_to_break else q,
                                    K, V, ids, starts, plan)
        attention.calls = 0
        return attention

    prompts = [torch.randint(0, 300, (n,)) for n in (20, 33)]
    for layer in (0, 2):
        model = tiny("llama")
        engine = Engine(model, num_pages=64, attention=wrong_rope(layer))
        bad = first_failure(layer_check(model, engine, prompts))
        assert bad == f"{layer}.attention", f"expected {layer}.attention, got {bad}"

    # A NaN anywhere must count as a failure.
    model = tiny("llama")
    engine = Engine(model, num_pages=64,
                    attention=lambda q, *a: reference_decode(q, *a) * float("nan"))
    assert first_failure(layer_check(model, engine, prompts)) == "0.attention"
    print("checker: found the broken layer every time")


def test_config():
    for bad in (dict(rope_parameters={"rope_type": "linear", "factor": 2.0, "rope_theta": 1e4}),):
        try:
            ModelConfig.from_hf(LlamaConfig(**COMMON, hidden_size=256, num_attention_heads=8, **bad))
        except ValueError:
            continue
        raise AssertionError(f"accepted an unsupported config: {bad}")
    print("config: unsupported models are rejected")


def main():
    test_family("qwen2")
    test_family("llama")
    test_finds_bugs()
    test_config()
    return 0


if __name__ == "__main__":
    sys.exit(main())
