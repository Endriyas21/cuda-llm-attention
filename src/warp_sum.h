#pragma once

// Adds x over the 32 threads of a warp. Every thread gets the total.
__device__ float warp_sum(float x) {
  for (int gap = 16; gap > 0; gap = gap / 2) {
    x += __shfl_xor_sync(0xffffffff, x, gap);  // swap with the thread gap away
  }
  return x;
}
