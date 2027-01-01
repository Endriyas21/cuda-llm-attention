"""Paged KV cache: keys and values stored in fixed-size pages."""
import torch

from runtime.pages import PageAllocator


class PagedKVCache(PageAllocator):
    """Each request owns a list of pages, so it can grow without moving old data.

    k and v have shape (layers, num_pages, kv_heads, page_size, head_dim).
    """

    def __init__(self, layers, num_pages, kv_heads, head_dim, page_size=16,
                 device="cuda", dtype=torch.half):
        super().__init__(num_pages, page_size)
        shape = (layers, num_pages, kv_heads, page_size, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.device = device

    def locate(self, rid, start, n):
        """Page number and slot inside the page for tokens start .. start + n - 1."""
        where = range(start, start + n)
        pages = [self.pages[rid][i // self.page_size] for i in where]
        slots = [i % self.page_size for i in where]
        return (torch.tensor(pages, device=self.device),
                torch.tensor(slots, device=self.device))

    def write(self, layer, pages, slots, k, v):
        """Store n tokens. k and v: (n, kv_heads, head_dim)."""
        self.k[layer][pages, :, slots] = k.to(self.k.dtype)
        self.v[layer][pages, :, slots] = v.to(self.v.dtype)

    def table(self, rids):
        """The page table the kernel reads.

        page_ids holds every request's pages back to back. Request r owns
        page_ids[page_starts[r]] up to page_ids[page_starts[r + 1] - 1].
        """
        ids, starts = [], [0]
        for rid in rids:
            ids.extend(self.pages[rid])
            starts.append(len(ids))
        return (torch.tensor(ids, dtype=torch.int32, device=self.device),
                torch.tensor(starts, dtype=torch.int32, device=self.device))
