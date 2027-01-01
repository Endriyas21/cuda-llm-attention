"""Hands out the fixed-size pages of the KV cache. No tensors, so it runs anywhere."""


class PageAllocator:
    """Each request owns a list of pages. A page is free or has exactly one owner."""

    def __init__(self, num_pages, page_size):
        self.num_pages, self.page_size = num_pages, page_size
        self.free_pages = list(range(num_pages - 1, -1, -1))  # pop() gives page 0 first
        self.pages = {}    # request id -> its page numbers, in order
        self.lengths = {}  # request id -> how many tokens it holds

    def needed(self, tokens):
        """How many pages this many tokens fill."""
        return -(-tokens // self.page_size)

    def is_full(self, rid):
        """True if the next token of this request needs a new page."""
        return self.lengths[rid] % self.page_size == 0

    def reserve(self, rid, n):
        """Make room for n more tokens. Returns the position of the first one."""
        start = self.lengths.get(rid, 0)
        extra = self.needed(start + n) - len(self.pages.get(rid, []))
        if extra > len(self.free_pages):
            raise MemoryError(f"need {extra} pages, only {len(self.free_pages)} free")
        owned = self.pages.setdefault(rid, [])
        owned.extend(self.free_pages.pop() for _ in range(extra))
        self.lengths[rid] = start + n
        return start

    def release(self, rid):
        """Give all pages of a request back."""
        self.free_pages.extend(reversed(self.pages.pop(rid)))
        del self.lengths[rid]

    def check(self):
        """Raises AssertionError if a page is lost, shared or owned by the wrong request."""
        used = [p for pages in self.pages.values() for p in pages]
        everywhere = sorted(self.free_pages + used)
        assert everywhere == list(range(self.num_pages)), "a page is lost or has two owners"
        assert self.pages.keys() == self.lengths.keys(), "pages without a length"
        for rid, pages in self.pages.items():
            want = self.needed(self.lengths[rid])
            assert len(pages) == want, f"request {rid} holds {len(pages)} pages, not {want}"
