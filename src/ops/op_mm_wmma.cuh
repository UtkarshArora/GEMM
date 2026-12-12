#pragma once

#include "../utils/check_error.cuh"
#include "../utils/tensor.cuh"

#include <mma.h>
#include <cuda_fp16.h>
#define HAS_TENSORCORE_OP_MM 1

using namespace nvcuda;

template <typename AT, typename BT, typename OT>
static void ensure_mm_shape_device(const Tensor<AT> &a,
                                   const Tensor<BT> &b,
                                   const Tensor<OT> &out)
{
    if (a.h != out.h || b.w != out.w || a.w != b.h)
        throw std::runtime_error("a,b,out tensor shape mismatch a:" +
                                 a.repr() + ", b:" + b.repr() + ", out:" + out.repr());

    if (a.on_device != b.on_device || a.on_device != out.on_device)
        throw std::runtime_error("a,b,out tensor device mismatch a:" +
                                 a.repr() + ", b:" + b.repr() + ", out:" + out.repr());
}

inline int ceil_div(int x, int y)
{
    return (x + y - 1) / y;
}

#define TILE_WIDTH 16

template <typename T>
__global__ void op_mm_kernel(const Tensor<T> A,
                             const Tensor<T> B,
                             Tensor<T> C)
{
    __shared__ T tile_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ T tile_B[TILE_WIDTH][TILE_WIDTH];

    int row = blockIdx.y * TILE_WIDTH + threadIdx.y;
    int col = blockIdx.x * TILE_WIDTH + threadIdx.x;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    T running_sum = (T)0.0f;

    int num_tiles = (A.w + TILE_WIDTH - 1) / TILE_WIDTH;

    for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx)
    {
        int a_col = tile_idx * TILE_WIDTH + tx;
        if (row < A.h && a_col < A.w)
            tile_A[ty][tx] = Index(A, row, a_col);
        else
            tile_A[ty][tx] = (T)0.0f;

        int b_row = tile_idx * TILE_WIDTH + ty;
        if (b_row < B.h && col < B.w)
            tile_B[ty][tx] = Index(B, b_row, col);
        else
            tile_B[ty][tx] = (T)0.0f;

        __syncthreads();

        for (int k = 0; k < TILE_WIDTH; ++k)
            running_sum += tile_A[ty][k] * tile_B[k][tx];

        __syncthreads();
    }

    if (row < C.h && col < C.w)
        Index(C, row, col) = running_sum;
}

template <typename T>
void op_mm(const Tensor<T> &A,
           const Tensor<T> &B,
           Tensor<T> &C)
{
    ensure_mm_shape_device(A, B, C);

    dim3 threadsPerBlock(TILE_WIDTH, TILE_WIDTH);
    dim3 numBlocks((C.w + threadsPerBlock.x - 1) / threadsPerBlock.x,
                   (C.h + threadsPerBlock.y - 1) / threadsPerBlock.y);

    op_mm_kernel<<<numBlocks, threadsPerBlock>>>(A, B, C);
    CUDA_OK(cudaGetLastError());
}

__global__ void op_mm_wmma_kernel_simple(const Tensor<half> A,
                                         const Tensor<half> B,
                                         Tensor<float> C)
{
    constexpr int M_TILE = 16;
    constexpr int N_TILE = 16;
    constexpr int K_TILE = 16;

    int tile_row = blockIdx.y;
    int tile_col = blockIdx.x;

    int base_row = tile_row * M_TILE;
    int base_col = tile_col * N_TILE;

    int M = C.h;
    int N = C.w;
    int K = A.w;

    if (base_row >= M || base_col >= N)
        return;

    __shared__ half shmem_A[M_TILE * K_TILE];
    __shared__ half shmem_B[K_TILE * N_TILE];
    __shared__ float shmem_C[M_TILE * N_TILE];

    int lane_id = threadIdx.x % 32;

    wmma::fragment<wmma::matrix_a, M_TILE, N_TILE, K_TILE, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, M_TILE, N_TILE, K_TILE, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, M_TILE, N_TILE, K_TILE, float> c_frag;

    wmma::fill_fragment(c_frag, 0.0f);

    for (int k0 = 0; k0 < K; k0 += K_TILE)
    {
        for (int idx = lane_id; idx < M_TILE * K_TILE; idx += 32)
        {
            int r = idx / K_TILE;
            int c = idx % K_TILE;

            int global_row = base_row + r;
            int global_col = k0 + c;

            half val = __float2half(0.0f);
            if (global_row < A.h && global_col < A.w)
                val = Index(A, global_row, global_col);

            shmem_A[idx] = val;
        }

        for (int idx = lane_id; idx < K_TILE * N_TILE; idx += 32)
        {
            int r = idx / N_TILE;
            int c = idx % N_TILE;

            int global_row = k0 + r;
            int global_col = base_col + c;

            half val = __float2half(0.0f);
            if (global_row < B.h && global_col < B.w)
                val = Index(B, global_row, global_col);

            shmem_B[idx] = val;
        }

        __syncthreads();

        wmma::load_matrix_sync(a_frag, shmem_A, K_TILE);
        wmma::load_matrix_sync(b_frag, shmem_B, N_TILE);

        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        __syncthreads();
    }

    wmma::store_matrix_sync(shmem_C, c_frag, N_TILE, wmma::mem_row_major);
    __syncthreads();

    for (int idx = lane_id; idx < M_TILE * N_TILE; idx += 32)
    {
        int r = idx / N_TILE;
        int c = idx % N_TILE;

        int global_row = base_row + r;
        int global_col = base_col + c;

        if (global_row < M && global_col < N)
            Index(C, global_row, global_col) = shmem_C[idx];
    }
}

inline void op_mm_wmma(const Tensor<half> &A,
                       const Tensor<half> &B,
                       Tensor<float> &C)
{
    ensure_mm_shape_device(A, B, C);

    dim3 blockDim(32, 1, 1);
    dim3 gridDim(ceil_div(C.w, 16),
                 ceil_div(C.h, 16),
                 1);

    op_mm_wmma_kernel_simple<<<gridDim, blockDim>>>(A, B, C);
    CUDA_OK(cudaGetLastError());
}

inline void op_mm(const Tensor<half> &A,
                  const Tensor<half> &B,
                  Tensor<float> &C)
{
    op_mm_wmma(A, B, C);
}
