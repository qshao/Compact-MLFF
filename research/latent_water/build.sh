#!/bin/bash
set -eu
cd "$(dirname "$0")"
"${NVCC:-nvcc}" -O3 -arch="${CUDA_ARCH:-sm_86}" -Xcompiler=-fPIC --shared stencil.cu -o stencil.so
"${NVCC:-nvcc}" -O3 -std=c++17 -DUSE_CUDA -I../../src/compact_mlff/runtime/native -arch="${CUDA_ARCH:-sm_86}" -Xcompiler=-fPIC --shared resident.cu -o resident.so
"${NVCC:-nvcc}" -O3 -arch="${CUDA_ARCH:-sm_86}" -Xcompiler=-fPIC --shared powers.cu -o powers.so
