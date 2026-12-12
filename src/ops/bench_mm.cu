// bench_mm.cu
#include <cuda_runtime.h>
#include <iostream>
#include <random>
#include <vector> // for std::vector
#include <cmath>

#include "../utils/check_error.cuh"
#include "../utils/tensor.cuh"
#include "op_mm.cuh" // adjust this path to run the different op_mm* files
using namespace std;

// ----------------- Timing helpers -----------------

float bench_mm_float(const Tensor<float> &A,
                     const Tensor<float> &B,
                     Tensor<float> &C,
                     int iters)
{
    op_mm(A, B, C);
    CUDA_OK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < iters; ++i)
    {
        op_mm(A, B, C);
    }
    cudaEventRecord(stop);
    CUDA_OK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return ms / iters; // average ms per call
}

#ifdef HAS_TENSORCORE_OP_MM
float bench_mm_tensorcore(const Tensor<half> &A_h,
                          const Tensor<half> &B_h,
                          Tensor<float> &C_f,
                          int iters)
{
    // Warm-up
    op_mm(A_h, B_h, C_f);
    CUDA_OK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < iters; ++i)
    {
        op_mm(A_h, B_h, C_f);
    }
    cudaEventRecord(stop);
    CUDA_OK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return ms / iters;
}
#endif

// ----------------- float -> half cast -----------------

__global__ void cast_float_to_half_kernel(const Tensor<float> in,
                                          Tensor<half> out)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < in.h && j < in.w)
    {
        float v = Index(in, i, j);
        Index(out, i, j) = __float2half(v);
    }
}

void tensor_cast_float_to_half(const Tensor<float> &in,
                               Tensor<half> &out)
{
    if (in.h != out.h || in.w != out.w || !in.on_device || !out.on_device)
    {
        throw std::runtime_error("tensor_cast_float_to_half: shape/device mismatch");
    }

    dim3 block(16, 16);
    dim3 grid((in.w + block.x - 1) / block.x,
              (in.h + block.y - 1) / block.y);

    cast_float_to_half_kernel<<<grid, block>>>(in, out);
    CUDA_OK(cudaGetLastError());
}

// ----------------- Compare results -----------------

float max_abs_diff(const Tensor<float> &C1,
                   const Tensor<float> &C2)
{
    if (C1.h != C2.h || C1.w != C2.w)
        throw std::runtime_error("max_abs_diff: shape mismatch");

    int n = C1.h * C1.w;
    std::vector<float> h1(n), h2(n);

    CUDA_OK(cudaMemcpy(h1.data(), C1.rawp, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h2.data(), C2.rawp, n * sizeof(float), cudaMemcpyDeviceToHost));

    float m = 0.0f;
    for (int i = 0; i < n; ++i)
    {
        float d = std::abs(h1[i] - h2[i]);
        if (d > m)
            m = d;
    }
    return m;
}

Tensor<float> make_random_device_tensor(int h, int w)
{
    Tensor<float> host(h, w, /*on_device=*/false);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    for (int i = 0; i < h; ++i)
        for (int j = 0; j < w; ++j)
            Index(host, i, j) = dist(rng);
    return host.toDevice();
}

int main()
{
    std::cout << "Enter M, K and N: ";
    int M, K, N;
    std::cin >> M >> K >> N;

    int iters = 50;

    std::cout << "M:" << M << ",K:" << K << ",N:" << N << std::endl;

    // 1) float tensors
    Tensor<float> A_f = make_random_device_tensor(M, K);
    Tensor<float> B_f = make_random_device_tensor(K, N);
    Tensor<float> C_float(M, N, /*on_device=*/true);

    // reference float matmul
    op_mm(A_f, B_f, C_float);
    CUDA_OK(cudaDeviceSynchronize());

    float t_float_ms = bench_mm_float(A_f, B_f, C_float, iters);

#ifdef HAS_TENSORCORE_OP_MM
    // 2) TensorCore path
    Tensor<float> C_tc(M, N, /*on_device=*/true);
    Tensor<half> A_h(M, K, /*on_device=*/true);
    Tensor<half> B_h(K, N, /*on_device=*/true);

    tensor_cast_float_to_half(A_f, A_h);
    tensor_cast_float_to_half(B_f, B_h);

    float t_tc_ms = bench_mm_tensorcore(A_h, B_h, C_tc, iters);
    float diff = max_abs_diff(C_float, C_tc);

    double flops = 2.0 * (double)M * (double)N * (double)K;
    double gflops_float = flops / (t_float_ms * 1e-3) / 1e9;
    double gflops_tc = flops / (t_tc_ms * 1e-3) / 1e9;

    std::cout << "Float kernel:      " << t_float_ms << " ms, "
              << gflops_float << " GFLOPs\n";
    std::cout << "TensorCore kernel: " << t_tc_ms << " ms, "
              << gflops_tc << " GFLOPs\n";
    std::cout << "Speedup (float / TC): " << (t_float_ms / t_tc_ms) << "x\n";
    std::cout << "Max |C_float - C_tc| = " << diff << "\n";
#else
    // Only float path available
    double flops = 2.0 * (double)M * (double)N * (double)K;
    double gflops_float = flops / (t_float_ms * 1e-3) / 1e9;

    std::cout << "Float kernel: " << t_float_ms << " ms, "
              << gflops_float << " GFLOPs\n";
    std::cout << "(TensorCore path not available in this build)\n";
#endif

    return 0;
}
