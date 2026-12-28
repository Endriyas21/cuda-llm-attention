# CUDA LLM attention

CUDA C++ attention kernels for LLM decoding, callable from PyTorch.

When an LLM writes text, every new token looks back at the keys and values of all earlier tokens. This library runs that step for many requests at once, each with its own length.

## What is inside

| File | What it does |
|---|---|
| `attention.cu`, `attention.py` | First version. Every request has the same length. Kept as the baseline. |
| `decode_kernel.h`, `decode.cu`, `decode.py` | Main kernel: grouped-query attention over a paged KV cache |
| `kv_cache.py` | Paged KV cache: reserve, write and release pages |
| `scheduler.py` | Splits long requests into chunks so GPU blocks get similar work |
| `jit.cu`, `jit.py` | Compiles the kernel at run time with NVRTC, with the sizes fixed |
| `triton_decode.py` | The same kernel in Triton, for comparison |
| `qwen.py` | Runs Qwen2.5 on this library and checks it against Hugging Face |
| `bench.py` | Speed of every version, PyTorch and FlashInfer |

## How the main kernel works

1. The scheduler cuts each request into chunks. One GPU block handles one chunk for one KV head.
2. Each of the block's 4 warps takes every 4th token. The 32 threads of a warp split one key among them, so each read covers memory that is side by side.
3. Softmax runs in one pass. Each query keeps its biggest score so far and rescales its sums when a bigger one appears.
4. All query heads that share a KV head are computed in the same block, so K and V are read once.
5. A second kernel joins the chunks of each request.

## Run it

Needs an NVIDIA GPU, the CUDA toolkit and PyTorch. `qwen.py` also needs `transformers`, and `bench.py` uses `flashinfer-python` if it is installed.

```bash
sh build.sh
python test_kv_cache.py
python test_attention.py
python test_decode.py --all
python bench.py
python qwen.py --jit
```

## Results

Measured on an NVIDIA Tesla T4 (peak memory bandwidth 320 GB/s). Each time is the median of 100 runs. 32 requests, 32 heads, head size 128, fp16, page size 16.

**Every request has 2,048 tokens**

| Version | Time | Share of peak bandwidth |
|---|---|---|
| First version (`attention.cu`) | 98.19 ms | 3.4% |
| Generic kernel | 13.88 ms | 24.2% |
| **JIT kernel** | **4.61 ms** | **72.8%** |

**Mixed lengths, 128 to 2,048 tokens**

| Version | Time | Share of peak bandwidth |
|---|---|---|
| Padded PyTorch | 4.22 ms | 42.2% |
| Generic kernel | 7.55 ms | 23.6% |
| Triton version (not tuned) | 12.70 ms | 14.0% |
| **JIT kernel** | **2.52 ms** | **70.8%** |
| FlashInfer | 2.38 ms | 75.0% |

- The scheduler did not split any request in this setup, because 1,024 blocks already keep the T4 busy. The next table shows a case where it does.
- The Triton version pads the query to 16 rows for `tl.dot`. With one query head per KV head, 15 of them are wasted.

**Few requests: 4 requests, 2 KV heads, 7 query heads per KV head, head size 64, mixed lengths**

| Version | Requests not split | Split into 18 chunks | Speedup |
|---|---|---|---|
| Generic kernel | 3.00 ms | 0.44 ms | 6.8x |
| **JIT kernel** | 0.675 ms | **0.119 ms** | **5.6x** |

For comparison, the Triton version takes 0.118 ms (split) and padded PyTorch takes 0.43 ms.

- Without splitting there are only 8 blocks for the T4's 40 cores, and everyone waits for the longest request.
- FlashInfer 0.7.8 is missing here because its kernel does not support 7 query heads per KV head.

**Qwen2.5-0.5B, JIT kernel**

- Same next token as Hugging Face in 99.9% of 1,024 steps. Both get the same previous tokens at each step.
- 822 tokens/s with 32 requests at a time.

## Limits

- One new token per request at a time. Prompts are processed with PyTorch attention.
- fp16 only. Head size must be a multiple of 32, up to 128.
- Up to 8 query heads per KV head.
- Pages are not shared between requests.
