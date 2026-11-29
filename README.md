# Optimize a CUDA Matmul Kernel

This tutorial explains how to write a CUDA SGEMM (single-precision matrix multiply) kernel, benchmark it, and profile it to find out *why* it is slow. For example, is it memory-bound or compute-bound? Each kernel fixes the bottleneck the profiler found in the previous one.

All kernels compute `C = alpha * (A @ B) + beta * C`, with `A` of shape MxK, `B` of shape KxN and `C` of shape MxN, all stored row-major.

All numbers below were measured on an **NVIDIA GeForce RTX 3070 Laptop GPU** (compute capability 8.6, 40 SMs).

## Project layout

```
src/kernels/     one header per kernel
src/benchmark/   one benchmark per kernel + bench_common.cuh (shared harness)
src/tests/       small correctness tests
profiles/        Nsight Compute reports (.ncu-rep)
img/             screenshots used in this README
```

## How to benchmark

Every benchmark uses the same harness, [bench_common.cuh](src/benchmark/bench_common.cuh). For each matrix size it:

1. Fills `A` and `B` with random values and copies them to the GPU **once**, so the timing measures only the kernel, not memory copies.
2. Runs the kernel once and compares the result with **cuBLAS**. It prints `PASS` or `FAIL` with the error `max|out - ref| / max|ref|`. Before this run `C` is filled with a huge value, so any element the kernel forgets to write makes it fail.
3. Runs 2 warmup launches, then times 10 launches with CUDA events and averages them.
4. Reports GFLOPS = `2 * M * N * K / time` (each output element needs K multiplies and K adds) and the percentage of cuBLAS performance.

```bash
cd src/benchmark
nvcc -O3 -lineinfo -o 1_naive_bench 1_naive_bench.cu -lcublas
./1_naive_bench          # all sizes: 256, 512, 1024, 2048, 4096
./1_naive_bench 1024     # a single size (useful for profiling)
```

`-lineinfo` lets Nsight Compute map its metrics back to source lines.

## How to profile

There are two Nsight tools:

| Tool | Question it answers |
|---|---|
| **Nsight Systems** (`nsys`) | Where does the *whole program* spend its time? (a timeline of copies and kernels) |
| **Nsight Compute** (`ncu`) | Why is *this one kernel* slow? (hardware counters) |

This tutorial uses Nsight Compute:

```bash
ncu --set full --import-source yes -k regex:sgemm -c 1 -f \
    -o profiles/1_naive_1024 src/benchmark/1_naive_bench 1024
ncu-ui profiles/1_naive_1024.ncu-rep      # open the report in the GUI
```

`-k` chooses which kernel to profile and `-c 1` profiles only its first launch. `ncu` replays the kernel many times to collect every counter, so always filter.

`ncu` also locks the GPU to its base clock (780 MHz here) so results are repeatable. Kernel durations in `ncu` are therefore longer than in the benchmark. Use `ncu` to compare kernels, not as real timing.

Read a report top-down:

1. **GPU Speed Of Light**: Compute % vs Memory %. Which one is near its limit?
2. **Memory Workload Analysis**: are the accesses coalesced (sectors per request), and do they hit in cache?
3. **Warp State Statistics**: what are warps stalled on?
4. **Compute Workload Analysis**: how busy are the math pipelines (FMA)?
5. **Occupancy**: how many warps fit on each SM?

---

## Kernel 1: Naive Implementation

Each thread computes one element of `C` with a dot product of a row of `A` and a column of `B`.

```C
__global__ void sgemm_naive_kernel(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta) {
    const uint x = blockIdx.x * blockDim.x + threadIdx.x;   // row of C
    const uint y = blockIdx.y * blockDim.y + threadIdx.y;   // column of C
    if (x < M && y < N) {
        float p = 0.0f;
        for (int k = 0; k < K; k++) {
            p += A[x * K + k] * B[k * N + y];
        }
        C[x * N + y] = alpha * p + beta * C[x * N + y];
    }
}
```

Launched with 32x32 thread blocks: `dim3 block(32, 32); dim3 grid(CEIL_DIV(M, 32), CEIL_DIV(N, 32));`

### Benchmark

Using this [benchmark file](src/benchmark/1_naive_bench.cu):

| Size | naive (ms) | GFLOPS | cuBLAS (ms) | cuBLAS GFLOPS | % of cuBLAS |
|---|---|---|---|---|---|
| 256 | 0.433 | 77 | 0.013 | 2501 | 3.1% |
| 512 | 2.99 | 90 | 0.055 | 4846 | 1.9% |
| 1024 | 16.7 | 129 | 0.238 | 9032 | 1.4% |
| 2048 | 128.2 | 134 | 1.67 | 10293 | 1.3% |
| 4096 | 1024 | 134 | 18.7 | 7356 | 1.8% |

The kernel is correct but reaches under 2% of cuBLAS. A 4096x4096 multiply takes a full second.

### Profile

Using Nsight Compute to see why this kernel is slow (size 1024):

![Nsight](img/1_naive/nsight_compute.png)

```
Compute (SM) Throughput   11.8 %
Memory Throughput         97.5 %   ← maxed out
  L1/TEX Cache            99.0 %   ← the cache next to each SM
  L2 Cache                 1.1 %
  DRAM                     0.5 %
```

Memory Throughput is at 97.5% while Compute Throughput is only 11.8%, so this kernel is **memory-bound**: the math units are idle, waiting on memory. But DRAM is barely used (0.5%) and the L1 hit rate is 99%, so the data is already in cache. The bottleneck is L1 itself, which is flooded with transactions because the memory accesses aren't coalesced.

### Why the accesses are not coalesced

GPU memory is accessed in **sectors** of 32 bytes. When the 32 threads of a warp read 32 consecutive floats (128 bytes), the hardware serves them with **4 sectors**. This is a *coalesced* access, and it is the ideal.

A warp is made of 32 threads with consecutive `threadIdx.x` and the same `threadIdx.y`. In this kernel `threadIdx.x` selects the **row** `x`, so within one warp:

- `A[x * K + k]`: 32 threads read 32 different rows, each `K * 4` bytes apart. That is **32 sectors**, and only 4 bytes of each 32-byte sector are used.
- `B[k * N + y]`: `y` is the same for all 32 threads, so they read the same address. That is **1 sector** (a broadcast).
- `C[x * N + y]`: 32 writes to 32 different rows, so **32 sectors**.

Nsight Compute's raw counters (the **Raw** page, or `ncu -i <report> --page raw --metrics ...`) confirm this exactly:

```
global loads:  1,108,344,826 sectors / 67,141,632 requests = 16.5 sectors per request   ← (32 + 1) / 2
global stores:     1,048,576 sectors /     32,768 requests = 32   sectors per request
```

The Warp State Statistics show the effect on the scheduler. A warp waits **126 cycles** between instructions on average, and 82% of that is **LG throttle**: the queue for global memory instructions is full.

The next kernel should fix the access pattern so neighbouring threads read neighbouring addresses.

---

## Kernel 2: Global Memory Coalescing

### What we changed and why

The arithmetic is identical; only the **mapping from threads to elements of C** changes. We use a 1D block of `32 * 32 = 1024` threads, and split `threadIdx.x` so that consecutive threads move along a **row** of `C` (consecutive columns):

```C
template <const uint BLOCKSIZE>
__global__ void sgemm_global_mem_coalesce_kernel(const float *A, const float *B, float *C, int M, int N, int K, float alpha, float beta) {
    const uint x = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);   // row: same for 32 consecutive threads
    const uint y = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);   // column: consecutive for consecutive threads

    if (x < M && y < N) {
        float p = 0.0f;
        for (int k = 0; k < K; k++) {
            p += A[x * K + k] * B[k * N + y];
        }
        C[x * N + y] = alpha * p + beta * C[x * N + y];
    }
}
```

Launched with `dim3 block(32 * 32); dim3 grid(CEIL_DIV(M, 32), CEIL_DIV(N, 32));`

Now, within one warp, all 32 threads share the same row `x` and have 32 consecutive columns `y`:

- `A[x * K + k]`: same address for the whole warp, so **1 sector** (broadcast).
- `B[k * N + y]`: 32 consecutive floats, so **4 sectors** (coalesced).
- `C[x * N + y]`: 32 consecutive floats, so **4 sectors** (coalesced).

> **Pitfall:** the tile offset must use `BLOCKSIZE`, not `blockDim`. Because the block is 1D, `blockDim.x` is 1024 and `blockDim.y` is 1. Writing `blockIdx.x * blockDim.x` jumps 1024 rows per block, so most threads fall outside the matrix and exit without computing. That version reported **22,600 GFLOPS**, which is above this GPU's FP32 peak (~16 TFLOPS). A result faster than the hardware's peak always means the kernel is skipping work, and the correctness check catches it.

### Benchmark

Using this [benchmark file](src/benchmark/2_global_mem_coalesce_bench.cu):

| Size | naive (ms) | coalesce (ms) | Speedup | coalesce GFLOPS | % of cuBLAS |
|---|---|---|---|---|---|
| 256 | 0.433 | 0.044 | 9.8x | 767 | 28% |
| 512 | 2.99 | 0.287 | 10.4x | 935 | 15% |
| 1024 | 16.7 | 2.82 | 5.9x | 761 | 9% |
| 2048 | 128.2 | 23.1 | 5.5x | 744 | 8% |
| 4096 | 1024 | 190 | 5.4x | 723 | 10% |

Changing only the indexing makes the kernel **5–10x faster**.

### Profile

Using Nsight Compute (size 1024), we see that:

![Nsight](img/2_coalesce/2.png)

```
Memory Throughput   85.9 %   (L1 87.5 %)
Compute Throughput  85.9 %   ← but FMA pipe is only 31.5 %
```

Comparing both kernels at size 1024:

| Metric | naive | coalesce | What it means |
|---|---|---|---|
| Load sectors per request | 16.5 | **2.5** | Loads are coalesced: (4 + 1) / 2 = 2.5 |
| Store sectors per request | 32 | **4** | Stores are perfectly coalesced |
| Load requests | 67.1 M | 67.1 M | Same number of load instructions, each far cheaper |
| DRAM read | 71 MB | 70 MB | Unchanged: DRAM was never the problem |
| Cycles between instructions per warp | 126 | 17.7 | Warps wait far less |
| Issue slots busy | 6% | 45% | The SM is actually working now |
| Duration under `ncu` | 36.5 ms | 5.0 ms | 7.3x faster at the locked clock |

The coalescing worked exactly as predicted: 2.5 sectors per load instead of 16.5.

**Be careful reading "Compute Throughput 85.9%".** It does *not* mean the kernel is doing a lot of math. In Nsight Compute, "Compute (SM) Throughput" is the utilization of the **busiest unit inside the SM**, and here that is the load/store path, not the math. The Compute Workload Analysis section shows that the FMA pipe, which does the actual multiply-adds, is only **31.5%** busy. The roofline note in the same report says the kernel reaches only **5% of the GPU's FP32 peak**.

So the kernel is still limited by memory, but for a different reason:

- **Kernel 1** wasted bandwidth: each load fetched 8x more sectors than it used.
- **Kernel 2** loads efficiently, but it issues **far too many loads**. Every multiply-add needs two global loads (one from `A`, one from `B`). Each element of `A` and `B` is fetched again from cache by many different threads: every element of `B` is read once by each of the M rows. The top stall is still **LG throttle** (about a third of the wait).

The fix is to stop fetching the same data from global memory over and over.

---

## Next: Kernel 3, Shared Memory Tiling

Each block will load a 32x32 tile of `A` and a 32x32 tile of `B` into **shared memory** once, and every thread in the block will reuse those values 32 times. This should cut global load requests by about 32x. The profile should show global load requests dropping sharply and FMA pipe utilization rising.
