# Baseline, v0.1

Measured on December 28, 2026, on one Tesla T4 (Kaggle), at tag `v0.1`. The commands are for the file layout at that tag.

| Number | Value | Command |
|---|---|---|
| JIT kernel, 32 requests of 2,048 tokens | 4.61 ms, 233 GB/s, 72.8% of peak | `python bench.py` |
| Against padded PyTorch, 128 to 2,048 tokens | 1.68x | `python bench.py` |
| Against FlashInfer, 128 to 2,048 tokens | 94% of its speed | `python bench.py` |
| Scheduler, JIT kernel, 4 requests | 0.675 ms to 0.119 ms, 5.6x | `python bench.py --requests 4 --kv-heads 2 --group 7 --head-dim 64` |
| Qwen2.5-0.5B, next-token agreement | 99.9% of 1,024 tokens | `python qwen.py --jit` |
| Qwen2.5-0.5B, decode speed | 822 tokens/s, batch 32 | `python qwen.py --jit` |
| Kernel tests | 429 of 429 passed | `python test_attention.py`, `python test_decode.py --all` |
