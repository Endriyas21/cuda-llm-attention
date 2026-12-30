"""The settings the engine needs from a model, read from its Hugging Face config."""
from dataclasses import dataclass

SUPPORTED = ("qwen2", "llama")


@dataclass(frozen=True)
class ModelConfig:
    family: str
    layers: int
    hidden: int
    heads: int       # query heads
    kv_heads: int    # sets of keys and values
    head_dim: int
    rope_theta: float

    @classmethod
    def from_hf(cls, c):
        if c.model_type not in SUPPORTED:
            raise ValueError(f"model type {c.model_type!r} is not supported, only {SUPPORTED}")
        rope = getattr(c, "rope_parameters", None) or getattr(c, "rope_scaling", None) or {}
        kind = rope.get("rope_type", rope.get("type", "default"))
        if kind != "default":
            raise ValueError(f"RoPE type {kind!r} is not supported")
        if getattr(c, "use_sliding_window", False):
            raise ValueError("sliding-window attention is not supported")
        theta = rope.get("rope_theta") or getattr(c, "rope_theta", None)
        if theta is None:
            raise ValueError("the config has no rope_theta")
        head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        return cls(c.model_type, c.num_hidden_layers, c.hidden_size, c.num_attention_heads,
                   c.num_key_value_heads, head_dim, float(theta))
