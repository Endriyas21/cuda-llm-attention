// The decode kernel. Built two ways from this one file:
//   decode.cu includes it and passes the sizes as arguments (generic version).
//   jit.cu compiles it while the program runs, with the sizes fixed (JIT version).
#include <cuda_fp16.h>

const int WARPS = 4;  // 4 warps of 32 threads = 128 threads per block

#ifdef JIT_D
const int MAX_G = JIT_G;
const int MAX_D = JIT_D;
#else
const int MAX_G = 8;    // most query heads that can share one KV head
const int MAX_D = 128;  // biggest head size
#endif

// Adds x over the 32 threads of a warp. Every thread gets the total.
__device__ float warp_sum(float x) {
  for (int gap = 16; gap > 0; gap = gap / 2) {
    x += __shfl_xor_sync(0xffffffff, x, gap);  // swap with the thread gap away
  }
  return x;
}

// One block handles one chunk of one request, for one KV head and the G query
// heads that share it. K and V are read once for all G queries.
//
// Softmax runs in one pass. For the words seen so far, each query keeps
//   m     the biggest score
//   total the sum of exp(score - m)
//   acc   the sum of exp(score - m) * value
// When a bigger score appears, total and acc shrink by exp(old m - new m).
//
//   q : requests, KVH * G, D            K, V : pages, KVH, P, D
//   part_ms : chunks, KVH, G, 2         part_acc : chunks, KVH, G, D
extern "C" __global__ void decode_kernel(
    const half* q, const half* K, const half* V,
    const int* page_ids, const int* page_starts,
    const int* chunk_req, const int* chunk_begin, const int* chunk_end,
    float* part_ms, float* part_acc, int arg_d, int arg_g, int arg_p, int arg_kvh) {
#ifdef JIT_D
  const int D = JIT_D, G = JIT_G, P = JIT_P, KVH = JIT_KVH;
#else
  const int D = arg_d, G = arg_g, P = arg_p, KVH = arg_kvh;
#endif
  const int PER = D / 32;  // each thread of a warp holds PER of the D numbers

  __shared__ float s_m[WARPS][MAX_G];
  __shared__ float s_total[WARPS][MAX_G];
  __shared__ float s_acc[WARPS][MAX_G][MAX_D];

  int c = blockIdx.x / KVH;      // my chunk
  int h = blockIdx.x % KVH;      // my KV head
  int warp = threadIdx.x / 32;   // each warp takes every 4th word
  int lane = threadIdx.x % 32;   // my place inside the warp
  int r = chunk_req[c];
  const int* my_pages = page_ids + page_starts[r];

  float my_q[MAX_G][MAX_D / 32];
  float m[MAX_G], total[MAX_G], acc[MAX_G][MAX_D / 32];
  float scale = 1.0f / sqrtf((float)D);
  for (int g = 0; g < G; g++) {
    const half* row = q + ((size_t)(r * KVH + h) * G + g) * D;
    m[g] = -1e30f;
    total[g] = 0.0f;
    for (int u = 0; u < PER; u++) {
      my_q[g][u] = __half2float(row[u * 32 + lane]) * scale;
      acc[g][u] = 0.0f;
    }
  }

  int end = chunk_end[c];
  for (int i = chunk_begin[c] + warp; i < end; i += WARPS) {
    // Word i is in slot i % P of the request's page number i / P.
    size_t row = (((size_t)my_pages[i / P] * KVH + h) * P + i % P) * D;
    float k[MAX_D / 32], v[MAX_D / 32];
    for (int u = 0; u < PER; u++) k[u] = __half2float(K[row + u * 32 + lane]);
    for (int u = 0; u < PER; u++) v[u] = __half2float(V[row + u * 32 + lane]);

    for (int g = 0; g < G; g++) {
      float score = 0.0f;
      for (int u = 0; u < PER; u++) score += my_q[g][u] * k[u];
      score = warp_sum(score);

      float new_m = fmaxf(m[g], score);
      float shrink = expf(m[g] - new_m);
      float w = expf(score - new_m);
      m[g] = new_m;
      total[g] = total[g] * shrink + w;
      for (int u = 0; u < PER; u++) acc[g][u] = acc[g][u] * shrink + w * v[u];
    }
  }

  // Combine the 4 warps in shared memory.
  for (int g = 0; g < G; g++) {
    if (lane == 0) {
      s_m[warp][g] = m[g];
      s_total[warp][g] = total[g];
    }
    for (int u = 0; u < PER; u++) s_acc[warp][g][u * 32 + lane] = acc[g][u];
  }
  __syncthreads();
  if (warp != 0) return;

  for (int g = 0; g < G; g++) {
    float big = s_m[0][g];
    for (int w = 1; w < WARPS; w++) big = fmaxf(big, s_m[w][g]);
    float sum = 0.0f;
    float shrink[WARPS];
    for (int w = 0; w < WARPS; w++) {
      shrink[w] = expf(s_m[w][g] - big);
      sum += s_total[w][g] * shrink[w];
    }
    size_t slot = (size_t)blockIdx.x * G + g;
    if (lane == 0) {
      part_ms[slot * 2] = big;
      part_ms[slot * 2 + 1] = sum;
    }
    for (int u = 0; u < PER; u++) {
      float a = 0.0f;
      for (int w = 0; w < WARPS; w++) a += s_acc[w][g][u * 32 + lane] * shrink[w];
      part_acc[slot * D + u * 32 + lane] = a;
    }
  }
}
