// Compiles decode_kernel.h while the program runs, using NVRTC.
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>

#include <cstdio>
#include <cstring>
#include <string>

static std::string ptx;    // result of the last compile
static std::string error;  // why the last call failed

extern "C" const char* jit_error() { return error.c_str(); }
extern "C" const char* jit_ptx() { return ptx.c_str(); }

// Turns C++ source into PTX, the GPU's assembly-like language. Returns 0 if it worked.
extern "C" int jit_compile(const char* source, const char** options, int count) {
  nvrtcProgram program;
  if (nvrtcCreateProgram(&program, source, "decode_kernel.h", 0, nullptr, nullptr)
      != NVRTC_SUCCESS) {
    error = "could not create the NVRTC program";
    return 1;
  }
  nvrtcResult result = nvrtcCompileProgram(program, count, options);
  if (result != NVRTC_SUCCESS) {
    size_t size = 0;
    nvrtcGetProgramLogSize(program, &size);
    error.assign(size, '\0');
    nvrtcGetProgramLog(program, &error[0]);
  } else {
    size_t size = 0;
    nvrtcGetPTXSize(program, &size);
    ptx.assign(size, '\0');
    nvrtcGetPTX(program, &ptx[0]);
  }
  nvrtcDestroyProgram(&program);
  return result == NVRTC_SUCCESS ? 0 : 1;
}

// Loads the last PTX onto the GPU. Returns the kernel, or null if it failed.
extern "C" void* jit_load() {
  int device;
  cudaGetDevice(&device);
  cudaSetDevice(device);  // makes sure this thread has the GPU ready
  CUmodule module;
  CUfunction kernel;
  CUresult result = cuModuleLoadData(&module, ptx.c_str());
  if (result == CUDA_SUCCESS) {
    result = cuModuleGetFunction(&kernel, module, "decode_kernel");
  }
  if (result != CUDA_SUCCESS) {
    const char* text = nullptr;
    cuGetErrorString(result, &text);
    error = text ? text : "unknown CUDA error";
    return nullptr;
  }
  return kernel;
}

extern "C" int jit_run(void* kernel, void** pointers, int blocks,
                       int D, int G, int P, int KVH) {
  void* args[14];
  for (int i = 0; i < 10; i++) args[i] = &pointers[i];
  args[10] = &D;
  args[11] = &G;
  args[12] = &P;
  args[13] = &KVH;
  CUresult result = cuLaunchKernel((CUfunction)kernel, blocks, 1, 1, 128, 1, 1,
                                   0, nullptr, args, nullptr);
  if (result == CUDA_SUCCESS) return 0;
  const char* text = nullptr;
  cuGetErrorString(result, &text);
  error = text ? text : "unknown CUDA error";
  return 1;
}
