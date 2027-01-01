# CUDA LLM attention

[![tests](https://github.com/Endriyas21/cuda-llm-attention/actions/workflows/tests.yml/badge.svg)](https://github.com/Endriyas21/cuda-llm-attention/actions/workflows/tests.yml)

CUDA C++ attention kernels for LLM decoding, callable from PyTorch.

When an LLM writes text, every new token looks back at the keys and values of all earlier tokens. This library runs that step for many requests at once, each with its own length.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture-dark.svg">
  <img alt="One decode step. The scheduler cuts requests of different lengths into chunks. In every layer, two GPUs each compute half of the attention heads and half of the MLP, read a paged KV cache, and add their halves with two all-reduces. Inside a GPU block, 4 warps share the tokens, 32 threads read a key side by side, and softmax takes one pass." src="docs/architecture-light.svg">
</picture>

*One decode step on two GPUs. On one GPU, the same steps run without the all-reduces.*

## What is inside

| Folder | What it holds |
|---|---|
| `src/` | CUDA code: the first kernel (`attention.cu`), the main kernel (`decode_kernel.h`, `decode.cu`), the fused kernels for the rest of a decode step (`fused.cu`) and the NVRTC part (`jit.cu`) |
| `runtime/` | Paged KV cache, scheduler, kernel wrappers, model config, the engine that runs Qwen2 and Llama models, the split over two GPUs (`parallel.py`) and the server for many requests (`server.py`) |
| `tools/` | Layer checker, model checker, step profiler, speed test, kernel benchmark, two-GPU benchmark and server workload |
| `tests/` | All tests. The cache, server, engine, checker and two-process tests need no GPU and run on every push |
| `results/` | Measured numbers |

The engine uses the weights and MLPs of the Hugging Face model. The rotary embedding, KV cache, layer loop, decode attention and decode norms are its own. Prompts still use the Hugging Face norms.

## How the main kernel works

1. The scheduler cuts each request into chunks. One GPU block handles one chunk for one KV head.
2. Each of the block's 4 warps takes every 4th token. The 32 threads of a warp split one key among them, so each read covers memory that is side by side.
3. Softmax runs in one pass. Each query keeps its biggest score so far and rescales its sums when a bigger one appears.
4. All query heads that share a KV head are computed in the same block, so K and V are read once.
5. A second kernel joins the chunks of each request.

## Run it

Needs an NVIDIA GPU, the CUDA toolkit and PyTorch. The engine and checkers also need `transformers`, and `tools/bench.py` uses `flashinfer-python` if it is installed.

```bash
sh src/build.sh
python -m tests.run_all
python -m tools.bench
python -m tools.check_model --model Qwen/Qwen2.5-0.5B --jit
python -m tools.check_model --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --jit
python -m tools.speed --model Qwen/Qwen2.5-0.5B --jit
python -m tools.profile_step --model Qwen/Qwen2.5-0.5B --jit
python -m tools.serve --model Qwen/Qwen2.5-0.5B --jit

# on two GPUs
torchrun --nproc-per-node 2 -m tools.check_model --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --jit
torchrun --nproc-per-node 2 -m tools.two_gpus --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --jit
```

## How the layer checker works

It runs the same tokens through Hugging Face in fp32, Hugging Face in fp16, and this engine in fp16. The gap between the first two comes only from fp16 rounding, so it is the floor. Every part of every layer passes if this engine's error is at most twice the floor there. The first part that fails is where to look for the bug. The last 16 tokens of each text go through the decode kernel one at a time, so the kernel itself is what gets checked.

## How one model runs on two GPUs

Each GPU holds half of every attention and MLP matrix, and half of the KV cache. Each layer needs two all-reduces, one after attention and one after the MLP, to add the two partial results. The embedding, norms and output layer are copied to both GPUs. Each process reads only its own share from disk, so the full model never has to fit on one GPU.

## What happens when something goes wrong

`runtime/server.py` runs many requests at once. Requests start in the order they arrive.

- **No free pages:** the request that started last gives back all its pages and waits at the front of the queue. Later it starts again, with the tokens it already made added to its prompt. The oldest request is never preempted, so the server always makes progress. Computing the keys and values again costs time, but nothing has to be copied out of the GPU.
- **Cancelled request:** its pages are free right away.
- **Wrong request:** an empty prompt, an unknown token or a request that can never fit is rejected with a reason.
- **NaN or infinity from the model:** only that request fails.
- **GPU error:** after a failed launch nothing on the GPU can be trusted, so every open request fails with the CUDA error, and new ones are rejected.

`tests/test_server.py` runs 1,000 random workloads with cancellations, a small page pool and faults put in on purpose. After every step it checks that each page is free or has exactly one owner. At the end, every finished request must have the same tokens as when it runs alone.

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

**Whole models, JIT kernel, checked against Hugging Face**

| | Qwen2.5-0.5B | TinyLlama-1.1B |
|---|---|---|
| Same next token as Hugging Face | 99.78% of 12,600 steps | 99.92% of 12,600 steps |
| Layer check | all 123 parts passed | all 113 parts passed |
| Error of the logits, compared with fp16 rounding alone | 0.99x | 0.94x |
| Decode speed, 32 requests at a time | 2,642 tokens/s | 1,993 tokens/s |

Both engines get the same previous tokens at every step, so one different choice does not affect the ones after it.

**Fewer GPU launches per decode step**

Profiling showed the GPU idle for more than half of each step, because Python could not launch its many small tasks fast enough. Two fused kernels, one matrix multiply for q, k and v, and sharing the rotary angles between layers removed most of the launches.

| | Qwen2.5-0.5B | TinyLlama-1.1B |
|---|---|---|
| GPU tasks per step | 1,797 → 378 | 1,648 → 347 |
| Time per step | 40.46 → 12.11 ms | 35.52 → 16.06 ms |
| **Speedup** | **3.3x** | **2.2x** |

Times are medians of 15 runs on the same GPU, taking turns between the two versions. Details are in [`results/faster_engine.md`](results/faster_engine.md).

**Two GPUs (T4s connected by PCIe, 32 requests at a time)**

| Model | One GPU | Two GPUs | Speedup | Same next token as Hugging Face |
|---|---|---|---|---|
| TinyLlama-1.1B | 15.54 ms | 13.84 ms | 1.12x | 99.83% of 12,600 steps |
| Qwen2.5-1.5B | 21.61 ms | 19.03 ms | 1.14x | 99.79% of 6,300 steps |
| Qwen2.5-7B | out of memory | 52.24 ms (613 tokens/s) | - | 99.72% of 2,520 steps |

- The point of the split is models that one GPU cannot run. With 8 requests, the two smaller models are 6 to 9% slower on two GPUs.
- Calling NCCL directly instead of through `torch.distributed` cut what each all-reduce adds to a TinyLlama step from 161 to 60 us. Before that, two GPUs were slower than one.

Details and the cost model are in [`results/two_gpus.md`](results/two_gpus.md).

**Server with too few pages (200 requests, up to 32 at a time)**

| | Qwen2.5-0.5B, enough pages | 40% of the pages | TinyLlama-1.1B, enough pages | 40% of the pages |
|---|---|---|---|---|
| Preemptions | 0 | 61 | 0 | 52 |
| Tokens/s, prompts included | 1,117 | 753 | 808 | 535 |

With 40% of the pages, no request is lost and the server is about a third slower. 349 of 353 finished requests have the same tokens in both runs. Details are in [`results/server.md`](results/server.md).

## Limits

- One new token per request at a time. Prompts are processed with PyTorch attention.
- fp16 only. Head size must be a multiple of 32, up to 128.
- Up to 8 query heads per KV head.
- Pages are not shared between requests.
- The server processes prompts one at a time, and a GPU error needs a new process. On two GPUs, an error on one GPU is not passed on to the other.
- The split needs a number of KV heads that divides evenly over the GPUs. Only two GPUs have been tested.
