// 所有 kernel benchmark 共用的部分：错误检查、计时、正确性检查（对比 cuBLAS）、输出
// 每个 benchmark 只需要提供 "怎么 launch 自己的 kernel"，然后调用 bench_main()
#pragma once

#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                       \
                    cudaGetErrorString(err_), __FILE__, __LINE__);            \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

#define CUBLAS_CHECK(call)                                                    \
    do {                                                                      \
        cublasStatus_t st_ = (call);                                          \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                   \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)st_,           \
                    __FILE__, __LINE__);                                      \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

// kernel 的 launch 函数：row-major，C = alpha * (A @ B) + beta * C
using LaunchFn = void (*)(const float* A, const float* B, float* C,
                          int M, int N, int K, float alpha, float beta);

// 计时：先 warmup，再跑 iters 次取平均（单位 ms）
template <typename F>
float time_ms(F launch, int warmup = 2, int iters = 10) {
    for (int i = 0; i < warmup; i++) launch();
    CUDA_CHECK(cudaGetLastError());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; i++) launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / iters;
}

// 以 cuBLAS 结果为参考：max|out - ref| / max|ref|
// （逐元素相对误差在 ref 接近 0 时会爆炸，且两者累加顺序不同，FP32 本身就有舍入差异）
inline float max_rel_err(const std::vector<float>& out, const std::vector<float>& ref) {
    float max_diff = 0.0f, max_ref = 0.0f;
    for (size_t i = 0; i < out.size(); i++) {
        if (!std::isfinite(out[i])) return INFINITY;   // fmax 会忽略 NaN，必须单独检查
        max_diff = std::fmax(max_diff, std::fabs(out[i] - ref[i]));
        max_ref  = std::fmax(max_ref,  std::fabs(ref[i]));
    }
    return max_diff / (max_ref + 1e-12f);
}

inline void bench(const char* name, LaunchFn launch, int size, cublasHandle_t handle) {
    int M = size, N = size, K = size;
    float alpha = 1.0f, beta = 0.0f;
    size_t bytes_A = (size_t)M * K * sizeof(float);
    size_t bytes_B = (size_t)K * N * sizeof(float);
    size_t bytes_C = (size_t)M * N * sizeof(float);

    // host 随机数据
    std::vector<float> A_h((size_t)M * K), B_h((size_t)K * N);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : A_h) v = dist(rng);
    for (auto& v : B_h) v = dist(rng);

    // device 内存只分配、拷贝一次，计时只包含 kernel 本身
    float *A_d, *B_d, *C_d;
    CUDA_CHECK(cudaMalloc(&A_d, bytes_A));
    CUDA_CHECK(cudaMalloc(&B_d, bytes_B));
    CUDA_CHECK(cudaMalloc(&C_d, bytes_C));
    CUDA_CHECK(cudaMemcpy(A_d, A_h.data(), bytes_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B_d, B_h.data(), bytes_B, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(C_d, 0, bytes_C));

    auto run_kernel = [&] { launch(A_d, B_d, C_d, M, N, K, alpha, beta); };
    // cuBLAS 是列主序：row-major 的 C = A @ B 等价于 col-major 的 C^T = B^T @ A^T
    auto run_cublas = [&] {
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                                 &alpha, B_d, N, A_d, K, &beta, C_d, N));
    };

    // 正确性：各跑一次，对比结果（beta = 0，所以 C 的旧值不影响结果）
    // 先把 C 填成一个很大的有限值（字节 0x7F -> 约 3.4e38）：kernel 漏写的元素会产生巨大误差
    // 不能用 NaN：kernel 会算 beta * C，而 0 * NaN = NaN
    std::vector<float> C_out((size_t)M * N), C_ref((size_t)M * N);
    CUDA_CHECK(cudaMemset(C_d, 0x7F, bytes_C));
    run_kernel();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(C_out.data(), C_d, bytes_C, cudaMemcpyDeviceToHost));
    run_cublas();
    CUDA_CHECK(cudaMemcpy(C_ref.data(), C_d, bytes_C, cudaMemcpyDeviceToHost));
    float err = max_rel_err(C_out, C_ref);
    bool ok = err < 1e-4f;

    float kernel_ms = time_ms(run_kernel);
    float cublas_ms = time_ms(run_cublas);

    double flops = 2.0 * M * N * K;   // 每个输出元素 K 次乘 + K 次加
    double kernel_gflops = flops / (kernel_ms * 1e6);
    double cublas_gflops = flops / (cublas_ms * 1e6);

    printf("%5d | %s %9.3f ms %8.1f GFLOPS | cuBLAS %8.3f ms %8.1f GFLOPS | %5.1f%% | %s (max rel err %.1e)\n",
           size, name, kernel_ms, kernel_gflops, cublas_ms, cublas_gflops,
           100.0 * kernel_gflops / cublas_gflops, ok ? "PASS" : "FAIL", err);

    CUDA_CHECK(cudaFree(A_d));
    CUDA_CHECK(cudaFree(B_d));
    CUDA_CHECK(cudaFree(C_d));
}

// 用法：./xxx_bench          跑全部尺寸
//       ./xxx_bench 1024     只跑一个尺寸（方便 ncu / nsys 分析）
inline int bench_main(const char* name, LaunchFn launch, int argc, char** argv) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s\n", prop.name);

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    if (argc > 1) {
        bench(name, launch, atoi(argv[1]), handle);
    } else {
        for (int size : {256, 512, 1024, 2048, 4096}) {
            bench(name, launch, size, handle);
        }
    }

    CUBLAS_CHECK(cublasDestroy(handle));
    return 0;
}
