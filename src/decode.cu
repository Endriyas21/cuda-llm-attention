#include "decode_kernel.h"
#include "errors.h"

// Joins the chunks of each request into the final answer.
// One block handles one request and one KV head. No thread needs another's
// result: each one computes its own output numbers from start to finish.
//   first : requests + 1 (request r owns chunks first[r] .. first[r + 1] - 1)
//   out   : requests, KVH * G, D
__global__ void merge_kernel(const float* part_ms, const float* part_acc,
                             const int* first, half* out, int D, int G, int KVH) {
  int r = blockIdx.x / KVH;
  int h = blockIdx.x % KVH;
  for (int n = threadIdx.x; n < G * D; n += blockDim.x) {
    int g = n / D;
    int d = n % D;
    float big = -1e30f;
    for (int c = first[r]; c < first[r + 1]; c++) {
      big = fmaxf(big, part_ms[(((size_t)c * KVH + h) * G + g) * 2]);
    }
    float total = 0.0f, a = 0.0f;
    for (int c = first[r]; c < first[r + 1]; c++) {
      size_t slot = ((size_t)c * KVH + h) * G + g;
      float shrink = expf(part_ms[slot * 2] - big);
      total += part_ms[slot * 2 + 1] * shrink;
      a += part_acc[slot * D + d] * shrink;
    }
    out[((size_t)(r * KVH + h) * G + g) * D + d] = __float2half(a / total);
  }
}

// Called from Python. The arrays are already in GPU memory.
extern "C" int run_decode(const half* q, const half* K, const half* V,
                           const int* page_ids, const int* page_starts,
                           const int* chunk_req, const int* chunk_begin,
                           const int* chunk_end, float* part_ms, float* part_acc,
                           int chunks, int D, int G, int P, int KVH) {
  int blocks = chunks * KVH;
  int threads = WARPS * 32;
  decode_kernel<<<blocks, threads>>>(q, K, V, page_ids, page_starts, chunk_req, chunk_begin, chunk_end, part_ms, part_acc, D, G, P, KVH);
  return CHECK_CUDA(cudaGetLastError());
}

extern "C" int run_merge(const float* part_ms, const float* part_acc,
                          const int* first, half* out, int requests,
                          int D, int G, int KVH) {
  int blocks = requests * KVH;
  merge_kernel<<<blocks, 128>>>(part_ms, part_acc, first, out, D, G, KVH);
  return CHECK_CUDA(cudaGetLastError());
}
