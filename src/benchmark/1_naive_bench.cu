// Build: nvcc -O3 -lineinfo -o 1_naive_bench 1_naive_bench.cu -lcublas   (-lineinfo 让 ncu 把指标对应到源码行)
// Usage: ./1_naive_bench [size]
#include "../kernels/1_naive.cuh"
#include "bench_common.cuh"

void launch_naive(const float* A, const float* B, float* C,
                  int M, int N, int K, float alpha, float beta) {
    dim3 block(32, 32);
    dim3 grid((M + 31) / 32, (N + 31) / 32);
    sgemm_naive_kernel<<<grid, block>>>(A, B, C, M, N, K, alpha, beta);
}

int main(int argc, char** argv) {
    return bench_main("naive", launch_naive, argc, argv);
}
