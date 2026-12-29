// Multiply two N x N matrices on the GPU: a simple kernel vs a tiled one.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#define TILE 16

#define CHECK(call)                                              \
    do {                                                         \
        cudaError_t err = (call);                                \
        if (err != cudaSuccess) {                                \
            printf("GPU error: %s\n", cudaGetErrorString(err));  \
            exit(1);                                             \
        }                                                        \
    } while (0)

// Version 1: each thread computes one output number, reading straight from GPU memory.
__global__ void matmul_simple(const float* A, const float* B, float* C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) return;
    float sum = 0.0f;
    for (int k = 0; k < n; k++) sum += A[row * n + k] * B[k * n + col];
    C[row * n + col] = sum;
}

// Version 2: a block of threads loads small tiles into fast shared memory and reuses them.
__global__ void matmul_tiled(const float* A, const float* B, float* C, int n) {
    __shared__ float tileA[TILE][TILE];
    __shared__ float tileB[TILE][TILE];
    int x = threadIdx.x, y = threadIdx.y;
    int row = blockIdx.y * TILE + y;
    int col = blockIdx.x * TILE + x;
    float sum = 0.0f;
    for (int start = 0; start < n; start += TILE) {
        tileA[y][x] = (row < n && start + x < n) ? A[row * n + start + x] : 0.0f;
        tileB[y][x] = (start + y < n && col < n) ? B[(start + y) * n + col] : 0.0f;
        __syncthreads();  // wait until the whole tile is loaded
        for (int k = 0; k < TILE; k++) sum += tileA[y][k] * tileB[k][x];
        __syncthreads();  // wait before overwriting the tile
    }
    if (row < n && col < n) C[row * n + col] = sum;
}

typedef void (*Kernel)(const float*, const float*, float*, int);

// Run a kernel several times and return the average time in milliseconds.
float time_kernel(Kernel kernel, const float* A, const float* B, float* C, int n) {
    dim3 block(TILE, TILE);
    dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    kernel<<<grid, block>>>(A, B, C, n);  // warm-up run, not timed
    CHECK(cudaGetLastError());

    const int runs = 5;
    CHECK(cudaEventRecord(start));
    for (int i = 0; i < runs; i++) kernel<<<grid, block>>>(A, B, C, n);
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return ms / runs;
}

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 2048;
    size_t bytes = (size_t)n * n * sizeof(float);
    std::vector<float> a(n * n), b(n * n), simple(n * n), tiled(n * n);
    for (int i = 0; i < n * n; i++) {
        a[i] = (float)(rand() % 10);
        b[i] = (float)(rand() % 10);
    }

    float *A, *B, *C;
    CHECK(cudaMalloc(&A, bytes));
    CHECK(cudaMalloc(&B, bytes));
    CHECK(cudaMalloc(&C, bytes));
    CHECK(cudaMemcpy(A, a.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(B, b.data(), bytes, cudaMemcpyHostToDevice));

    float t1 = time_kernel(matmul_simple, A, B, C, n);
    CHECK(cudaMemcpy(simple.data(), C, bytes, cudaMemcpyDeviceToHost));
    float t2 = time_kernel(matmul_tiled, A, B, C, n);
    CHECK(cudaMemcpy(tiled.data(), C, bytes, cudaMemcpyDeviceToHost));

    // Check that both versions give the same answer.
    for (int i = 0; i < n * n; i++) {
        if (fabsf(simple[i] - tiled[i]) > 1e-4f * fabsf(simple[i])) {
            printf("WRONG result at position %d\n", i);
            return 1;
        }
    }

    double ops = 2.0 * n * n * n;
    printf("Size %d x %d, results match\n", n, n);
    printf("Simple: %8.2f ms  %7.1f GFLOP/s\n", t1, ops / (t1 * 1e6));
    printf("Tiled:  %8.2f ms  %7.1f GFLOP/s\n", t2, ops / (t2 * 1e6));

    CHECK(cudaFree(A));
    CHECK(cudaFree(B));
    CHECK(cudaFree(C));
    return 0;
}
