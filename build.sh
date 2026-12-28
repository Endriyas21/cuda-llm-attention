#!/bin/sh
# Builds the libraries that the Python files load. Needs nvcc.
set -e
cd "$(dirname "$0")"
CUDA="${CUDA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")}"
FLAGS="-O3 -std=c++17 -shared -Xcompiler -fPIC"
nvcc $FLAGS attention.cu -o libattention.so
nvcc $FLAGS decode.cu -o libdecode.so
nvcc $FLAGS jit.cu -o libjit.so -L"$CUDA/lib64" -L"$CUDA/lib64/stubs" -lnvrtc -lcuda
echo "built libattention.so, libdecode.so and libjit.so"
