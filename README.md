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

Not measured yet.

## Limits

- One new token per request at a time. Prompts are processed with PyTorch attention.
- fp16 only. Head size must be a multiple of 32, up to 128.
- Up to 8 query heads per KV head.
- Pages are not shared between requests.
