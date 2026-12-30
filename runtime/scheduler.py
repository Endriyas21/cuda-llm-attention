"""Splits long requests into chunks so GPU blocks get similar amounts of work."""
import torch

MIN_CHUNK = 256       # smaller chunks cost more in merging than they save
BLOCKS_PER_CORE = 8   # aim for this many blocks per GPU core (SM)


class Plan:
    """Chunk c covers tokens begin[c] .. end[c] - 1 of request req[c].

    Request r owns chunks first[r] .. first[r + 1] - 1.
    """

    def __init__(self, req, begin, end, first, device):
        def ints(x):
            return torch.tensor(x, dtype=torch.int32, device=device)
        self.num_chunks = len(req)
        self.num_requests = len(first) - 1
        self.req, self.begin, self.end = ints(req), ints(begin), ints(end)
        self.first = ints(first)
        self.buffers = None  # scratch memory for decode, shared by all layers of a step


def chunk_size(lengths, kv_heads, page_size, cores):
    """Tokens per chunk: total work shared over the blocks we want to run."""
    size = max(MIN_CHUNK, sum(lengths) * kv_heads // (cores * BLOCKS_PER_CORE))
    return -(-size // page_size) * page_size  # round up to whole pages


def make_plan(lengths, kv_heads, page_size, device="cuda", split=True):
    """Only depends on the lengths, so one plan serves every layer of a step."""
    if min(lengths) < 1:
        raise ValueError("every request needs at least one token")
    if split:
        cuda = torch.device(device).type == "cuda"
        cores = (torch.cuda.get_device_properties(device).multi_processor_count
                 if cuda else 40)
        size = chunk_size(lengths, kv_heads, page_size, cores)
    else:
        size = max(lengths)
    req, begin, end, first = [], [], [], [0]
    for r, length in enumerate(lengths):
        for start in range(0, length, size):
            req.append(r)
            begin.append(start)
            end.append(min(start + size, length))
        first.append(len(req))
    return Plan(req, begin, end, first, device)
