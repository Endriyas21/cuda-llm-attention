#include <cuda_fp16.h>

#include "errors.h"

const int T = 128;       // threads in each block
const int MAX_W = 2048;  // the most words one job can have

// Adds the T boxes of s across the threads of one block. The total ends up in s[0].
// t is the calling thread's number. T must be a power of 2.
__device__ void add_up(float* s, int t) {
  __syncthreads();  // wait until every thread has filled its box
  for (int gap = 1; gap < T; gap = gap * 2) {
    if (t % (2 * gap) == 0) {
      s[t] = s[t] + s[t + gap];
    }
    __syncthreads();  // wait before the next round
  }
}

// The same rounds, but keeps the biggest number instead of the sum.
__device__ void max_up(float* s, int t) {
  __syncthreads();
  for (int gap = 1; gap < T; gap = gap * 2) {
    if (t % (2 * gap) == 0) {
      s[t] = fmaxf(s[t], s[t + gap]);
    }
    __syncthreads();
  }
}

// One block handles one job (one head of one request).
// Each thread handles words t, t + T, t + 2T, ...
//   q : jobs * D        K : jobs * W * D        V : jobs * W * D
//   out : jobs * D
__global__ void attention_kernel(const half* q, const half* K,
                                 const half* V, half* out, int W, int D) {
  __shared__ float s[T];      // for add_up, one box per thread
  __shared__ float e[MAX_W];  // the score, then exp(score - biggest), for every word

  int job = blockIdx.x;
  int t = threadIdx.x;

  // Skip the jobs before mine.
  const half* my_q = q + job * D;
  const half* my_K = K + job * W * D;
  const half* my_V = V + job * W * D;
  half* my_out = out + job * D;

  // Score my words: dot product of the query and the key, over sqrt(D).
  float my_max = -1e30f;
  for (int i = t; i < W; i += T) {
    float score = 0.0f;
    for (int j = 0; j < D; j++) {
      score += __half2float(my_q[j]) * __half2float(my_K[i * D + j]);
    }
    e[i] = score / sqrtf((float)D);
    my_max = fmaxf(my_max, e[i]);
  }

  // Find the biggest score. expf overflows above about 88, so we subtract the
  // biggest score first. The largest exponent is then 0, and softmax is unchanged.
  s[t] = my_max;
  max_up(s, t);
  float biggest = s[0];
  __syncthreads();  // everyone reads s[0] before s is reused

  float my_total = 0.0f;
  for (int i = t; i < W; i += T) {
    e[i] = expf(e[i] - biggest);
    my_total += e[i];
  }

  // Softmax total over all words.
  s[t] = my_total;
  add_up(s, t);
  float total = s[0];
  __syncthreads();  // everyone reads s[0] before s is reused

  // Mix the values, one output number at a time.
  for (int j = 0; j < D; j++) {
    float my_part = 0.0f;
    for (int i = t; i < W; i += T) {
      my_part += e[i] / total * __half2float(my_V[i * D + j]);
    }
    s[t] = my_part;
    add_up(s, t);
    if (t == 0) {
      my_out[j] = __float2half(s[0]);
    }
  }
}

// Called from Python. The arrays are already in GPU memory.
extern "C" int run_attention(const half* q, const half* K, const half* V,
                              half* out, int jobs, int W, int D) {
  attention_kernel<<<jobs, T>>>(q, K, V, out, W, D);
  return CHECK_CUDA(cudaGetLastError());
}
