"""Finds the first layer where our engine disagrees with Hugging Face.

Three runs see the same tokens:
  truth  Hugging Face in fp32
  floor  Hugging Face in fp16. Its error comes only from fp16 rounding.
  ours   our engine in fp16
A part passes if its error is at most LIMIT times the floor's error there.
"""
import torch

LIMIT = 2.0
TINY = 1e-6  # keeps the rule sensible where the floor is exactly 0
PARTS = ("input_norm", "attention", "mlp_norm", "mlp", "output")


def errors(a, b):
    """Max absolute error, relative error and cosine similarity of a against b."""
    a, b = a.double().flatten(), b.double().flatten()
    return {"max": (a - b).abs().max().item(),
            "relative": ((a - b).norm() / b.norm()).item(),
            "cosine": torch.nn.functional.cosine_similarity(a, b, dim=0).item()}


@torch.no_grad()
def record_hf(model, sequences, last):
    """What every part of the Hugging Face model puts out, for the last tokens."""
    record, hooks = {}, []

    def watch(name, module):
        def hook(_, __, out):
            out = out[0] if isinstance(out, tuple) else out
            record.setdefault(name, []).append(out[0, -last:].float().cpu())
        hooks.append(module.register_forward_hook(hook))

    body = model.model
    watch("embedding", body.embed_tokens)
    for i, layer in enumerate(body.layers):
        watch(f"{i}.input_norm", layer.input_layernorm)
        watch(f"{i}.attention", layer.self_attn)
        watch(f"{i}.mlp_norm", layer.post_attention_layernorm)
        watch(f"{i}.mlp", layer.mlp)
        watch(f"{i}.output", layer)
    watch("final_norm", body.norm)
    watch("logits", model.lm_head)
    try:
        for ids in sequences:
            model(ids[None], use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return {name: torch.cat(rows) for name, rows in record.items()}


@torch.no_grad()
def record_ours(engine, sequences, last):
    """The same for our engine. The last tokens go through the decode kernel one by one."""
    record = {}
    for ids in sequences:
        engine.prefill("check", ids[:-last])
        for t in ids[-last:]:
            engine.step(["check"], t[None], record)
        engine.cache.release("check")
    return {name: torch.cat(rows).float().cpu() for name, rows in record.items()}


def compare(truth, floor, ours, limit=LIMIT):
    """One row per part, in the order the model runs them."""
    rows = []
    for name in truth:
        f, o = errors(floor[name], truth[name]), errors(ours[name], truth[name])
        rows.append({"name": name, "floor": f["relative"], **o,
                     "ok": o["relative"] <= limit * f["relative"] + TINY})
    return rows


def first_failure(rows):
    """Name of the first part that fails, or None. A NaN error counts as a failure."""
    return next((r["name"] for r in rows if not r["ok"]), None)


def show(rows):
    """Print one line per layer, then the inside of the first layer that fails."""
    def line(r):
        ratio = f"{r['relative'] / r['floor']:.2f}" if r["floor"] else "-"
        print(f"{r['name']:16s} {r['floor']:10.2e} {r['relative']:10.2e} {ratio:>7s} "
              f"{r['max']:10.2e} {r['cosine']:10.6f}  {'ok' if r['ok'] else 'FAIL'}")

    print(f"{'part':16s} {'floor':>10s} {'ours':>10s} {'ratio':>7s} {'max error':>10s} {'cosine':>10s}")
    for r in rows:
        if "." not in r["name"] or r["name"].endswith(".output"):
            line(r)
    bad = first_failure(rows)
    if bad:
        print(f"\nfirst failure: {bad}")
        if "." in bad:
            layer = bad.split(".")[0] + "."
            for r in rows:
                if r["name"].startswith(layer):
                    line(r)
