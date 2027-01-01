// Remembers why a CUDA call failed, with the file and line.
#pragma once
#include <cuda_runtime.h>

#include <string>

static std::string error_text;

static int check_cuda(cudaError_t code, const char* file, int line) {
  if (code == cudaSuccess) return 0;
  error_text = std::string(file) + ":" + std::to_string(line) + ": " +
               cudaGetErrorName(code) + ", " + cudaGetErrorString(code);
  return 1;
}

// Returns 0 if the call worked, and 1 if not. Python then asks for last_error().
// A launch with <<< >>> returns nothing itself, so check cudaGetLastError() after it.
#define CHECK_CUDA(call) check_cuda((call), __FILE__, __LINE__)

extern "C" const char* last_error() { return error_text.c_str(); }
