#!/bin/sh
# Builds the libraries that the Python files load. Needs nvcc.
set -e
cd "$(dirname "$0")"
CUDA="${CUDA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")}"
FLAGS="-O3 -std=c++17 -shared -Xcompiler -fPIC"
mkdir -p ../build
nvcc $FLAGS attention.cu -o ../build/libattention.so
nvcc $FLAGS decode.cu -o ../build/libdecode.so
nvcc $FLAGS fused.cu -o ../build/libfused.so
nvcc $FLAGS jit.cu -o ../build/libjit.so -L"$CUDA/lib64" -lnvrtc -ldl
echo "built libattention.so, libdecode.so, libfused.so and libjit.so in build/"
