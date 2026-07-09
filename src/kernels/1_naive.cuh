#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cublas_v2.h>
#include <cstdlib>

/**
* Matrix size: M*K * K*N = M*N
*/


__global__ void sgemm_native(int M, int N, int K, float alpha, const float *A, const float *B, float beta, float *C) {
  const uint x = blockDim.x * blockDim.x + threadIdx.x;
  const uint y = blockDim.y * blockDim.y + threadIdx.y;

  if (x < M && y < N) {
    float tmp = 0;
    for (int i = 0; i < K; i++) {
      tmp += A[x * K + i] * B[i * N + y];
    }
    C[x * N + y] = alpha * tmp + beta * C[x * N + y];
  }
}