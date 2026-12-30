"""Checks the page bookkeeping. Runs on the CPU: python -m tests.test_kv_cache"""
import torch

from runtime.kv_cache import PagedKVCache


def read(cache, rid):
    """Collect a request's keys through its page table."""
    pages, slots = cache.locate(rid, 0, cache.lengths[rid])
    return cache.k[0][pages, :, slots]


def main():
    cache = PagedKVCache(layers=1, num_pages=6, kv_heads=2, head_dim=32,
                         page_size=4, device="cpu")
    want = {0: [], 1: []}
    # Two requests take turns growing, so their pages get mixed together.
    for rid, n in [(0, 3), (1, 5), (0, 4), (1, 1), (0, 2)]:
        start = cache.reserve(rid, n)
        k = torch.randn(n, 2, 32).half()
        cache.write(0, *cache.locate(rid, start, n), k, k)
        want[rid].append(k)
    for rid in want:
        assert torch.equal(read(cache, rid), torch.cat(want[rid]))

    ids, starts = cache.table([1, 0])
    assert starts.tolist() == [0, 2, 5]
    assert ids.tolist() == cache.pages[1] + cache.pages[0]

    before = dict(cache.lengths)
    try:
        cache.reserve(2, 100)
        raise AssertionError("should have run out of pages")
    except MemoryError:
        assert cache.lengths == before and 2 not in cache.pages

    cache.release(0)
    cache.release(1)
    assert sorted(cache.free_pages) == list(range(6))
    print("kv cache: all checks passed")


if __name__ == "__main__":
    main()
