"""Slow, simple version of the decode kernel in PyTorch. Lets tests run without a GPU."""
import torch


def reference_decode(q, K, V, page_ids, page_starts, plan, run=None):
    """Same inputs and output as runtime.decode.decode. Computes in fp32."""
    R, H, D = q.shape
    _, KVH, P, _ = K.shape
    group = H // KVH
    rows = []
    for r in range(R):
        length = int(plan.end[plan.first[r + 1] - 1])  # the last chunk ends the request
        pages = page_ids[page_starts[r]:page_starts[r + 1]].long()
        # (pages, kv_heads, P, D) -> (heads, tokens, D)
        k, v = (x[pages].transpose(0, 1).flatten(1, 2)[:, :length].float()
                .repeat_interleave(group, dim=0) for x in (K, V))
        score = (k * q[r].float()[:, None, :]).sum(-1) / D ** 0.5
        rows.append((score.softmax(-1)[:, :, None] * v).sum(1))
    return torch.stack(rows).to(q.dtype)
