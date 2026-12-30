# Faster engine: fewer GPU launches per decode step

Measured on December 30, 2026, on one Tesla T4 (Colab), 32 requests at a time, JIT kernel.

## The problem

One decode step of the Phase 1 engine, from `tools/profile_step.py`:

| | Qwen2.5-0.5B | TinyLlama-1.1B |
|---|---|---|
| Whole step | 37.24 ms | 33.53 ms |
| Python done launching | 35.74 ms | 32.77 ms |
| GPU busy | 13.29 ms (36%) | 16.01 ms (48%) |
| GPU tasks | 1,797 | 1,648 |
| Python time per task | 19.9 us | 19.9 us |

Going from 1 to 32 requests made a step only 4 to 5% slower. So the limit was launching tasks, not the work inside them.

## The changes

- `norm_kernel` does a whole RMSNorm in one launch.
- `prepare_kernel` rotates q and k, and writes k and v into the cache, in one launch.
- q, k and v come from one matrix multiply instead of three.
- The rotary angles and scratch buffers are set up once per step.

## Speed

Commit `3d11a4d` (before) against `c6a91e7` (after). Both ran on the same GPU in turns: 3 turns of 5 runs, 127 decode steps per run. `speed_compare.ipynb` repeats the measurement.

| Model | Version | Median step | Fastest | Slowest | Tokens/s |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | before | 40.46 ms | 37.45 ms | 79.12 ms | 791 |
| Qwen2.5-0.5B | after | **12.11 ms** | 11.75 ms | 15.34 ms | **2,642** |
| TinyLlama-1.1B | before | 35.52 ms | 33.97 ms | 70.47 ms | 901 |
| TinyLlama-1.1B | after | **16.06 ms** | 15.65 ms | 16.53 ms | **1,993** |

The speedup is 3.34x for Qwen and 2.21x for TinyLlama. Comparing the fastest runs gives 3.19x and 2.17x, so the slow outliers do not explain it.

## What limits a step now

| | Qwen2.5-0.5B | TinyLlama-1.1B |
|---|---|---|
| Python done launching | 10.37 ms | 9.56 ms |
| GPU busy | 7.39 ms (62%) | 13.45 ms (93%) |
| GPU tasks | 378 | 347 |

TinyLlama is now limited by the GPU. Qwen is still limited by Python.

## Checks

- `python -m tests.run_all`: all tests passed, including `tests/test_fused.py`.
- Next-token agreement with Hugging Face: 12,572 of 12,600 for Qwen and 12,590 of 12,600 for TinyLlama.
- Layer check: all 123 and 113 parts passed.
