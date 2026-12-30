"""Paged KV cache: keys and values stored in fixed-size pages."""
import torch


class PagedKVCache:
    """Each request owns a list of pages, so it can grow without moving old data.

    k and v have shape (layers, num_pages, kv_heads, page_size, head_dim).
    """

    def __init__(self, layers, num_pages, kv_heads, head_dim, page_size=16,
                 device="cuda", dtype=torch.half):
        shape = (layers, num_pages, kv_heads, page_size, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.page_size = page_size
        self.device = device
        self.free_pages = list(range(num_pages - 1, -1, -1))  # pop() gives page 0 first
        self.pages = {}    # request id -> its page numbers, in order
        self.lengths = {}  # request id -> how many tokens it holds

    def reserve(self, rid, n):
        """Make room for n more tokens. Returns the position of the first one."""
        start = self.lengths.get(rid, 0)
        needed = (start + n + self.page_size - 1) // self.page_size
        extra = needed - len(self.pages.get(rid, []))
        if extra > len(self.free_pages):
            raise MemoryError(f"need {extra} pages, only {len(self.free_pages)} free")
        owned = self.pages.setdefault(rid, [])
        owned.extend(self.free_pages.pop() for _ in range(extra))
        self.lengths[rid] = start + n
        return start

    def release(self, rid):
        """Give all pages of a finished request back."""
        self.free_pages.extend(reversed(self.pages.pop(rid)))
        del self.lengths[rid]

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
