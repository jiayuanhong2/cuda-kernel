// Build: nvcc -O3 -lineinfo -o 2_global_mem_coalesce_bench 2_global_mem_coalesce_bench.cu -lcublas
// Usage: ./2_global_mem_coalesce_bench [size]
#include "../kernels/2_kernel_global_mem_coalesce.cuh"
#include "bench_common.cuh"

constexpr uint BLOCKSIZE = 32;

void launch_coalesce(const float* A, const float* B, float* C,
                     int M, int N, int K, float alpha, float beta) {
    // 1D block：BLOCKSIZE * BLOCKSIZE 个线程，每个 block 负责 C 的一个 32x32 tile
    dim3 block(BLOCKSIZE * BLOCKSIZE);
    dim3 grid((M + BLOCKSIZE - 1) / BLOCKSIZE, (N + BLOCKSIZE - 1) / BLOCKSIZE);
    sgemm_global_mem_coalesce_kernel<BLOCKSIZE><<<grid, block>>>(A, B, C, M, N, K, alpha, beta);
}

int main(int argc, char** argv) {
    return bench_main("coalesce", launch_coalesce, argc, argv);
}
