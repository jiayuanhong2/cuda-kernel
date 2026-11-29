#include <cublas_v2.h>

/**
 * MxK @ KxN -> MxN
 * C = alpha * (A @ B) + beta * C
 */


template <const uint BLOCKSIZE>
__global__ void sgemm_global_mem_coalesce_kernel(const float *A, const float *B, float *C, int M, int N, int K, float alpha, float beta) {
    // block 是 1D 的（blockDim.x = BLOCKSIZE * BLOCKSIZE），所以 tile 偏移要用 BLOCKSIZE，不能用 blockDim
    const uint x = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);
    const uint y = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);

    if (x < M && y < N) {
        float p = 0.0f;
        for (int k = 0; k < K; k++) {
            p += A[x * K + k] * B[k * N + y];
        }
        C[x * N + y] = alpha * p + beta * C[x * N + y];
    }
}