#include <cuda_fp16.h>

const int T = 128;       // threads in each block

// One block handles one job (one head of one request).
// Each thread handles words t, t + T, t + 2T, ...
//   q : jobs * D        K : jobs * W * D
//   scores : jobs * W
__global__ void attention_kernel(const half* q, const half* K,
                                 float* scores, int W, int D) {
  int job = blockIdx.x;
  int t = threadIdx.x;

  // Skip the jobs before mine.
  const half* my_q = q + job * D;
  const half* my_K = K + job * W * D;
  float* my_scores = scores + job * W;

  // Score my words: dot product of the query and the key, over sqrt(D).
  for (int i = t; i < W; i += T) {
    float score = 0.0f;
    for (int j = 0; j < D; j++) {
      score += __half2float(my_q[j]) * __half2float(my_K[i * D + j]);
    }
    my_scores[i] = score / sqrtf((float)D);
  }
}

// Called from Python. The arrays are already in GPU memory.
extern "C" void run_attention(const half* q, const half* K, float* scores,
                              int jobs, int W, int D) {
  attention_kernel<<<jobs, T>>>(q, K, scores, W, D);
}
