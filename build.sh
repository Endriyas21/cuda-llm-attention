#!/bin/sh
# Builds the libraries that the Python files load. Needs nvcc.
set -e
cd "$(dirname "$0")"
FLAGS="-O3 -std=c++17 -shared -Xcompiler -fPIC"
nvcc $FLAGS attention.cu -o libattention.so
nvcc $FLAGS decode.cu -o libdecode.so
echo "built libattention.so and libdecode.so"
