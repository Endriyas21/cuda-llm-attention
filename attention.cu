#include <cuda_fp16.h>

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

// One block handles one job (one head of one request).
// Each thread handles words t, t + T, t + 2T, ...
//   q : jobs * D        K : jobs * W * D
//   fracs : jobs * W
__global__ void attention_kernel(const half* q, const half* K,
                                 float* fracs, int W, int D) {
  __shared__ float s[T];      // for add_up, one box per thread
  __shared__ float e[MAX_W];  // exp(score) for every word

  int job = blockIdx.x;
  int t = threadIdx.x;

  // Skip the jobs before mine.
  const half* my_q = q + job * D;
  const half* my_K = K + job * W * D;
  float* my_fracs = fracs + job * W;

  // Score my words: dot product of the query and the key, over sqrt(D).
  float my_total = 0.0f;
  for (int i = t; i < W; i += T) {
    float score = 0.0f;
    for (int j = 0; j < D; j++) {
      score += __half2float(my_q[j]) * __half2float(my_K[i * D + j]);
    }
    e[i] = expf(score / sqrtf((float)D));
    my_total += e[i];
  }

  // Softmax total over all words.
  s[t] = my_total;
  add_up(s, t);
  float total = s[0];

  // Each word's fraction of the attention.
  for (int i = t; i < W; i += T) {
    my_fracs[i] = e[i] / total;
  }
}

// Called from Python. The arrays are already in GPU memory.
extern "C" void run_attention(const half* q, const half* K, float* fracs,
                              int jobs, int W, int D) {
  attention_kernel<<<jobs, T>>>(q, K, fracs, W, D);
}
