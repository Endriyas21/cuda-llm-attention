# CUDA attention kernel

A CUDA C++ attention kernel for single-token LLM decoding, callable from PyTorch.

Work in progress.

## How it works

- One GPU block handles one job (one head of one request).
- The words are dealt out to the block's 128 threads: thread `t` takes words `t`, `t + 128`, `t + 256`, ...
- Threads combine their results in shared memory, in rounds, for the softmax total and for each output number.
- Inputs and outputs are fp16. The math is done in fp32.

## Use it

Needs an NVIDIA GPU, `nvcc` and PyTorch.

```bash
sh build.sh
python test_attention.py
```

```python
from attention import attention
out = attention(q, K, V)  # q: (jobs, D), K and V: (jobs, W, D), fp16 on the GPU
```

## Limits

- At most 2,048 words per job.
- Every job in a batch has the same number of words.
- Not optimized or benchmarked yet.
