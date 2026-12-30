# Phase 1: two model families

Measured on December 30, 2026, on one Tesla T4 (Kaggle).

| Check | Result | Command |
|---|---|---|
| All tests | passed (first kernel 63, generic 146, JIT 146, Triton 74) | `python -m tests.run_all` |
| Qwen2.5-0.5B, next-token agreement | 12,579 of 12,600 (99.83%) | `python -m tools.check_model --model Qwen/Qwen2.5-0.5B --jit` |
| Qwen2.5-0.5B, layer check | 123 of 123 parts | same command |
| TinyLlama-1.1B, next-token agreement | 12,584 of 12,600 (99.87%) | `python -m tools.check_model --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --jit` |
| TinyLlama-1.1B, layer check | 113 of 113 parts | same command |
| Qwen2.5-0.5B, decode speed | 845 tokens/s, batch 32 | `python -m tools.speed --model Qwen/Qwen2.5-0.5B --jit` |
| TinyLlama-1.1B, decode speed | 942 tokens/s, batch 32 | `python -m tools.speed --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --jit` |

The notebook has two GPUs, but only one was used. `nvidia-smi topo -m` shows them connected as PHB (PCIe through the CPU, no NVLink).
