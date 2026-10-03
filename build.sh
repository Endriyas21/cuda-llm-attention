#!/bin/sh
# Builds libattention.so, the library that attention.py loads.
set -e
cd "$(dirname "$0")"
nvcc -O3 -shared -Xcompiler -fPIC attention.cu -o libattention.so
