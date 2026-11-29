#include "../kernels/1_naive.cuh"
#include <iostream>

void sgemm_naive(float* A_h, float* B_h, float* C_h, int M, int N, int K, float alpha, float beta) {
    float *A_d, *B_d, *C_d;
    cudaMalloc((void**)&A_d, M * K * sizeof(float));
    cudaMalloc((void**)&B_d, K * N * sizeof(float));
    cudaMalloc((void**)&C_d, M * N * sizeof(float));

    cudaMemcpy(A_d, A_h, M * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(B_d, B_h, K * N * sizeof(float), cudaMemcpyHostToDevice);

    dim3 dimGrid(ceil(M / 32.0), ceil(N / 32.0));
    dim3 dimBlock(32, 32);
    sgemm_naive_kernel<<<dimGrid, dimBlock>>>(A_d, B_d, C_d, M, N, K, alpha, beta);
    
    cudaMemcpy(C_h, C_d, M * N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);
}

void verify(float A[], float B[], int n) {
    float epsilon = 1e-3f;
    for (int i = 0; i < n; i++) {
        if (abs(A[i] - B[i]) > epsilon) {
            std::cout << "error\n";
            return;
        }
    }
    std::cout << "passed!\n";
}

void test_simple_matrix() {
    float A[] = {1, 2, 3, 4, 5, 6};
    float B[] = {7, 8, 9, 10, 11, 12};
    float C[] = {1, 1, 1, 1};
    float expected[] = {58, 64, 139, 154};
    sgemm_naive(A, B, C, 2, 2, 3, 1.0f, 0.0f);
    verify(C, expected, 4);
}


int main() {
    float *A_h, *B_h, *C_h;
    int M, N, K;
    float alpha, beta;
    A_h = (float*) malloc(sizeof(float) * M * K);
    B_h = (float*) malloc(sizeof(float) * K * N);
    C_h = (float*) malloc(sizeof(float) * M * N);

    test_simple_matrix();

    free(A_h);
    free(B_h);
    free(C_h);
}