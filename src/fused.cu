// Two kernels that replace long chains of small PyTorch operations.
// Each one is a single launch, so Python has far fewer tasks to hand out.
#include <cuda_fp16.h>

#include "errors.h"
#include "warp_sum.h"

// RMSNorm: out = weight * x / sqrt(mean(x * x) + eps), one block per row.
//   x, out : rows * N        weight : N
__global__ void norm_kernel(const half* x, const half* weight, half* out,
                            int N, float eps) {
  __shared__ float s[4];  // one partial sum per warp
  int t = threadIdx.x;
  const half* my_x = x + (size_t)blockIdx.x * N;
  half* my_out = out + (size_t)blockIdx.x * N;

  float sum = 0.0f;
  for (int n = t; n < N; n += blockDim.x) {
    float v = __half2float(my_x[n]);
    sum += v * v;
  }
  sum = warp_sum(sum);
  if (t % 32 == 0) s[t / 32] = sum;
  __syncthreads();
  float scale = 1.0f / sqrtf((s[0] + s[1] + s[2] + s[3]) / N + eps);

  for (int n = t; n < N; n += blockDim.x) {
    my_out[n] = __float2half(__half2float(weight[n]) * __half2float(my_x[n]) * scale);
  }
}

// Applies the rotary embedding to q and k, and writes k and v into the KV cache.
// One block per request. A row of qkv holds H * D numbers of q, then KVH * D of
// k, then KVH * D of v.
//   cosine, sine : rows * D / 2        page, slot : where each new token goes
//   q_out : rows, H, D                 K, V : pages, KVH, P, D
__global__ void prepare_kernel(const half* qkv, const float* cosine, const float* sine,
                               const int* page, const int* slot, half* q_out,
                               half* K, half* V, int H, int KVH, int D, int P) {
  int r = blockIdx.x;
  int half_d = D / 2;
  const half* row = qkv + (size_t)r * (H + 2 * KVH) * D;
  const float* c = cosine + r * half_d;
  const float* s = sine + r * half_d;

  // q and k: number d is rotated together with the number half_d away.
  for (int n = threadIdx.x; n < (H + KVH) * D; n += blockDim.x) {
    int head = n / D;
    int d = n % D;
    float x = __half2float(row[n]);
    float y;
    if (d < half_d) {
      y = x * c[d] - __half2float(row[n + half_d]) * s[d];
    } else {
      y = x * c[d - half_d] + __half2float(row[n - half_d]) * s[d - half_d];
    }
    if (head < H) {
      q_out[((size_t)r * H + head) * D + d] = __float2half(y);
    } else {
      size_t place = (((size_t)page[r] * KVH + head - H) * P + slot[r]) * D + d;
      K[place] = __float2half(y);
    }
  }

  // v is only copied.
  const half* v = row + (H + KVH) * D;
  for (int n = threadIdx.x; n < KVH * D; n += blockDim.x) {
    size_t place = (((size_t)page[r] * KVH + n / D) * P + slot[r]) * D + n % D;
    V[place] = v[n];
  }
}

// Called from Python. The arrays are already in GPU memory.
extern "C" int run_norm(const half* x, const half* weight, half* out,
                         int rows, int N, float eps) {
  norm_kernel<<<rows, 128>>>(x, weight, out, N, eps);
  return CHECK_CUDA(cudaGetLastError());
}

extern "C" int run_prepare(const half* qkv, const float* cosine, const float* sine,
                            const int* page, const int* slot, half* q_out, half* K,
                            half* V, int rows, int H, int KVH, int D, int P) {
  prepare_kernel<<<rows, 128>>>(qkv, cosine, sine, page, slot, q_out, K, V, H, KVH, D, P);
  return CHECK_CUDA(cudaGetLastError());
}
