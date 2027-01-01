# Server: preemption, cancellation and errors

Measured on December 31, 2026, on one Tesla T4, fp16, JIT kernel.

## Random workloads with faults (CPU)

`python -m tests.test_server --seeds 1000` uses a toy model that keeps its tokens in the real page allocator and reads them back at every step, so a wrong page changes the output.

| What happened in 1,000 workloads | Count |
|---|---|
| Preemptions | 1,089 |
| Requests cancelled | 1,421 |
| Requests failed, by a NaN or an engine failure | 1,795 |
| Engine failures put in on purpose | 166 |
| Requests finished, all with the right tokens | 5,605 |
| Of those, preempted at least once | 621 |

The page and queue rules held after every step. The test also finds three bugs put in on purpose: a cancelled request that keeps its pages, a preempted request that loses a token, and a page that is freed twice.

## Real models with too few pages (GPU)

`tools/serve.py`: 200 requests with prompts of 16 to 1,024 tokens and 16 to 192 new tokens, up to 32 at a time, about 10% of them picked to be cancelled. Both runs get the same requests at the same steps. The second has 40% of the pages that the first one used.

| | Qwen2.5-0.5B, enough | Few | TinyLlama-1.1B, enough | Few |
|---|---|---|---|---|
| Most pages in use | 868 | 347 | 786 | 314 |
| Preemptions | 0 | 61 | 0 | 52 |
| Steps | 730 | 1,226 | 743 | 1,378 |
| Seconds | 16.9 | 25.0 | 23.1 | 34.9 |
| Tokens/s, prompts included | 1,117 | 753 | 808 | 535 |
| Same tokens, requests never preempted | | 132 of 134 | | 138 of 138 |
| Same tokens, requests preempted | | 42 of 42 | | 37 of 39 |

With few pages the server makes 33 to 34% fewer tokens per second. Not every request can have the same tokens in fp16. A preempted request computes its keys and values again in one pass, and a different batch splits the work differently. Both can change the rounding, and one different token changes all the ones after it. In the CPU tests with real model code, which use fp32, the tokens were always the same.

Tokens/s is lower than in `tools/speed.py`, because it includes the prompts and the batch is not always full (about 25 tokens per step with enough pages).

## GPU errors

`tests/test_errors.py` on the T4:

- A launch with 0 blocks is reported as `fused.cu:77: cudaErrorInvalidValue, invalid argument`, and the GPU can go on.
- A kernel sent to memory that does not exist ends with `CUDA error: an illegal memory access was encountered`. All requests fail with that message, all pages come back, and new requests are rejected.
