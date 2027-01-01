// Compiles decode_kernel.h while the program runs, using NVRTC.
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <nvrtc.h>

#include <cstdio>
#include <cstring>
#include <string>

static std::string ptx;    // result of the last compile
static std::string error;  // why the last call failed

// The driver library, libcuda.so.1, comes with the GPU driver and not with the
// CUDA toolkit. Some machines have no copy that the linker can find, so we open
// it while running. decltype(&f) means "a pointer to a function like f".
static struct {
  decltype(&cuModuleLoadData) load = nullptr;
  decltype(&cuModuleGetFunction) get = nullptr;
  decltype(&cuLaunchKernel) launch = nullptr;
  decltype(&cuGetErrorString) message = nullptr;
} driver;

static bool open_driver() {
  if (driver.message) return true;
  void* lib = dlopen("libcuda.so.1", RTLD_NOW);
  if (!lib) {
    error = dlerror();
    return false;
  }
  driver.load = (decltype(driver.load))dlsym(lib, "cuModuleLoadData");
  driver.get = (decltype(driver.get))dlsym(lib, "cuModuleGetFunction");
  driver.launch = (decltype(driver.launch))dlsym(lib, "cuLaunchKernel");
  driver.message = (decltype(driver.message))dlsym(lib, "cuGetErrorString");
  if (driver.load && driver.get && driver.launch && driver.message) return true;
  driver.message = nullptr;
  error = "libcuda.so.1 is missing a function we need";
  return false;
}

static void save_error(CUresult result) {
  const char* text = nullptr;
  driver.message(result, &text);
  error = text ? text : "unknown CUDA error";
}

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
  if (!open_driver()) return nullptr;
  int device;
  cudaError_t ready = cudaGetDevice(&device);
  if (ready == cudaSuccess) ready = cudaSetDevice(device);  // this thread needs the GPU ready
  if (ready != cudaSuccess) {
    error = cudaGetErrorString(ready);
    return nullptr;
  }
  CUmodule module;
  CUfunction kernel;
  CUresult result = driver.load(&module, ptx.c_str());
  if (result == CUDA_SUCCESS) {
    result = driver.get(&kernel, module, "decode_kernel");
  }
  if (result != CUDA_SUCCESS) {
    save_error(result);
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
  CUresult result = driver.launch((CUfunction)kernel, blocks, 1, 1, 128, 1, 1,
                                  0, nullptr, args, nullptr);
  if (result == CUDA_SUCCESS) return 0;
  save_error(result);
  return 1;
}
