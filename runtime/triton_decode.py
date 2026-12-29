"""The same decode kernel written in Triton. Uses tl.dot, which can use Tensor Cores."""
import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(q_ptr, k_ptr, v_ptr, page_ids, page_starts, chunk_req, chunk_begin,
            chunk_end, ms_ptr, acc_ptr, scale, D: tl.constexpr, G: tl.constexpr,
            ROWS: tl.constexpr, P: tl.constexpr, KVH: tl.constexpr):
    item = tl.program_id(0)
    c = item // KVH
    h = item % KVH
    r = tl.load(chunk_req + c)
    begin = tl.load(chunk_begin + c)
    end = tl.load(chunk_end + c)
    first = tl.load(page_starts + r)

    g = tl.arange(0, ROWS)  # G query heads, padded to at least 16 rows for tl.dot
    d = tl.arange(0, D)
    s = tl.arange(0, P)
    real = g < G
    q = tl.load(q_ptr + ((r * KVH + h) * G + g)[:, None] * D + d[None, :],
                mask=real[:, None], other=0.0)

    m = tl.full([ROWS], -1e30, tl.float32)
    total = tl.zeros([ROWS], tl.float32)
    acc = tl.zeros([ROWS, D], tl.float32)
    for i in range(begin, end, P):  # one page at a time
        page = tl.load(page_ids + first + i // P).to(tl.int64)
        where = (page * KVH + h) * P * D + s[:, None] * D + d[None, :]
        used = (i + s) < end
        k = tl.load(k_ptr + where, mask=used[:, None], other=0.0)
        v = tl.load(v_ptr + where, mask=used[:, None], other=0.0)
        score = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale
        score = tl.where(used[None, :], score, -1e30)
        new_m = tl.maximum(m, tl.max(score, axis=1))
        shrink = tl.exp(m - new_m)
        w = tl.exp(score - new_m[:, None])
        total = total * shrink + tl.sum(w, axis=1)
        acc = acc * shrink[:, None] + tl.dot(w.to(tl.float16), v, out_dtype=tl.float32)
        m = new_m

    slot = item.to(tl.int64) * G + g
    tl.store(ms_ptr + slot * 2, m, mask=real)
    tl.store(ms_ptr + slot * 2 + 1, total, mask=real)
    tl.store(acc_ptr + slot[:, None] * D + d[None, :], acc, mask=real[:, None])


def partials(q, K, V, page_ids, page_starts, plan):
    """Runs the first stage. Returns the same part_ms and part_acc as the CUDA kernel."""
    _, H, D = q.shape
    _, KVH, P, _ = K.shape
    if P < 16:
        raise ValueError("the Triton version needs a page size of at least 16")
    G = H // KVH
    n = plan.num_chunks
    part_ms = torch.empty(n, KVH, G, 2, device=q.device)
    part_acc = torch.empty(n, KVH, G, D, device=q.device)
    _kernel[(n * KVH,)](q, K, V, page_ids, page_starts, plan.req, plan.begin,
                        plan.end, part_ms, part_acc, D ** -0.5, D=D, G=G,
                        ROWS=16, P=P, KVH=KVH)
    return part_ms, part_acc


def triton_decode(q, K, V, page_ids, page_starts, plan):
    """Same inputs and output as decode.decode. The merge stage is shared."""
    from runtime import decode
    R, H, D = q.shape
    KVH = K.shape[1]
    q = q.contiguous()
    part_ms, part_acc = partials(q, K, V, page_ids, page_starts, plan)
    out = torch.empty_like(q)
    decode._load().run_merge(part_ms.data_ptr(), part_acc.data_ptr(),
                             plan.first.data_ptr(), out.data_ptr(),
                             R, D, H // KVH, KVH)
    return out
