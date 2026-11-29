#include <cublas_v2.h>

/**
 * MxK @ KxN -> MxN
 * C = alpha * (A @ B) + beta * C
 */

__global__ void sgemm_naive_kernel(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta) {
    const uint x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < M && y < N) {
        float p = 0.0f;
        for (int k = 0; k < K; k++) {
            p += A[x * K + k] * B[k * N + y];
        }
        C[x * N + y] = alpha * p + beta * C[x * N + y];
    }
}