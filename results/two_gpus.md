# One model on two GPUs

Measured on December 30, 2026, on two Tesla T4s (Kaggle), fp16, JIT kernel. The GPUs are connected through PCIe and the CPU (PHB), with no NVLink.

## Results

Median time of a decode step. TinyLlama and Qwen2.5-1.5B: 6 runs of 127 steps. Qwen2.5-7B: 4 runs.

| Model | Batch | One GPU | Two GPUs | Speedup | Tokens/s on two |
|---|---|---|---|---|---|
| TinyLlama-1.1B | 8 | 12.34 ms | 13.49 ms | 0.91x | 593 |
| TinyLlama-1.1B | 16 | 12.87 ms | 14.47 ms | 0.89x | 1,106 |
| TinyLlama-1.1B | 32 | 15.54 ms | 13.84 ms | **1.12x** | 2,312 |
| Qwen2.5-1.5B | 8 | 17.14 ms | 18.27 ms | 0.94x | 438 |
| Qwen2.5-1.5B | 16 | 18.96 ms | 18.10 ms | 1.05x | 884 |
| Qwen2.5-1.5B | 32 | 21.61 ms | 19.03 ms | **1.14x** | 1,682 |
| Qwen2.5-7B | 8 | out of memory | 40.02 ms | - | 200 |
| Qwen2.5-7B | 16 | out of memory | 42.82 ms | - | 374 |
| Qwen2.5-7B | 32 | out of memory | 52.24 ms | - | 613 |

On one T4 (14.56 GiB), the weights of Qwen2.5-7B load, but 1.75 GiB for the keys of the KV cache no longer fits. That cache has the default size of 65,536 tokens. On two GPUs, each one uses 10.60 GB.

## Making the all-reduce cheaper

The first version called `torch.distributed`, and two GPUs were slower than one at every batch size (TinyLlama at batch 32: 0.88x). Each all-reduce added about 160 us to a step, at every batch size. An all-reduce alone took 54 to 74 us.

- First guess: running all-reduces back to back hides waiting time that a real step has. Wrong. Placed between matrix multiplies, they looked even cheaper.
- What the measurements showed: Python spends 110 to 116 us in each call during a real step. When the GPU has no work waiting, that time is added to the step.
- Letting the GPUs talk directly (`NCCL_P2P_LEVEL=SYS`) changed little: 159 instead of 162 us.
- Calling NCCL directly through ctypes did help:

| Batch 32 | `torch.distributed` | Direct NCCL call |
|---|---|---|
| Python time per call | 114 us | 37 us |
| Added to a TinyLlama step, per all-reduce | 161 us | 60 us |
| TinyLlama, two GPUs | 18.27 ms | 13.84 ms |
| Qwen2.5-1.5B, two GPUs | 25.21 ms | 19.03 ms |
| Qwen2.5-7B, two GPUs | 52.36 ms | 52.24 ms |

The 7B model gains nothing, because its GPUs always have work waiting.

## Cost model

One all-reduce takes `a + bytes / b`. Fits from three runs give a = 13 to 15 us and b = 3.6 to 3.7 GB/s. Two estimates for a step, starting from the step time without all-reduces:

- Python hidden: add `a + bytes / b` per all-reduce. Right if the GPU always has work waiting.
- Python counts: also add the Python time per call. Right if the GPU waits for Python.

| Model | Batch | Python hidden | Python counts | Measured |
|---|---|---|---|---|
| TinyLlama-1.1B | 8 | 11.68 | 13.23 | 13.49 ms |
| TinyLlama-1.1B | 16 | 12.32 | 13.93 | 14.47 ms |
| TinyLlama-1.1B | 32 | 13.34 | 14.96 | 13.84 ms |
| Qwen2.5-1.5B | 8 | 15.67 | 17.64 | 18.27 ms |
| Qwen2.5-1.5B | 16 | 16.43 | 18.41 | 18.10 ms |
| Qwen2.5-1.5B | 32 | 17.90 | 19.92 | 19.03 ms |
| Qwen2.5-7B | 8 | 39.55 | 41.52 | 40.02 ms |
| Qwen2.5-7B | 16 | 41.81 | 43.86 | 42.82 ms |
| Qwen2.5-7B | 32 | 51.60 | 53.68 | 52.24 ms |

For the 7B model, the first estimate is within 2.4%. For the small models the step lies between the two, or up to 4% above the second one.

## Checks

| Model | Same next token as Hugging Face | Layer check | All-reduce |
|---|---|---|---|
| TinyLlama-1.1B | 12,578 of 12,600 | 113 of 113 parts | direct |
| Qwen2.5-0.5B | 12,577 of 12,600 | 123 of 123 parts | `torch.distributed` |
| Qwen2.5-1.5B | 6,287 of 6,300 | 143 of 143 parts | `torch.distributed` |
| Qwen2.5-7B | 2,513 of 2,520 | not run, fp32 does not fit | direct |

`tests/test_direct_reduce.py` checks that both kinds of call give exactly the same sums.
