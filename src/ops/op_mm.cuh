#pragma once

#include "../utils/check_error.cuh"
#include "../utils/tensor.cuh"

#include <mma.h>
#include <cuda_fp16.h>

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

#define TILE_WIDTH 16

template <typename T>
__global__ void op_mm_kernel(const Tensor<T> A, const Tensor<T> B, Tensor<T> C)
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
        {
            tile_A[ty][tx] = Index(A, row, a_col);
        }
        else
        {
            tile_A[ty][tx] = (T)0.0f;
        }

        int b_row = tile_idx * TILE_WIDTH + ty;
        if (b_row < B.h && col < B.w)
        {
            tile_B[ty][tx] = Index(B, b_row, col);
        }
        else
        {
            tile_B[ty][tx] = (T)0.0f;
        }

        __syncthreads();

        for (int k = 0; k < TILE_WIDTH; ++k)
        {
            running_sum += tile_A[ty][k] * tile_B[k][tx];
        }

        __syncthreads();
    }

    if (row < C.h && col < C.w)
    {
        Index(C, row, col) = running_sum;
    }
}

template <typename T>
void op_mm(const Tensor<T> &A, const Tensor<T> &B, Tensor<T> &C)
{
    ensure_mm_shape_device(A, B, C);

    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks((C.w + threadsPerBlock.x - 1) / threadsPerBlock.x,
                   (C.h + threadsPerBlock.y - 1) / threadsPerBlock.y);

    op_mm_kernel<<<numBlocks, threadsPerBlock>>>(A, B, C);
    CUDA_OK(cudaGetLastError());
}

inline int ceil_div(int x, int y)
{
    return (x + y - 1) / y;
}
__global__ void op_mm_wmma_kernel_multiwarp(const Tensor<half> A,
                                            const Tensor<half> B,
                                            Tensor<float> C)
{
    constexpr int WMMA_M = 16;
    constexpr int WMMA_N = 16;
    constexpr int WMMA_K = 16;

    constexpr int WARPS_PER_BLOCK_M = 2;
    constexpr int WARPS_PER_BLOCK_N = 2;
    constexpr int WARPS_PER_BLOCK = WARPS_PER_BLOCK_M * WARPS_PER_BLOCK_N;
    constexpr int THREADS_PER_WARP = 32;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * THREADS_PER_WARP;

    constexpr int BLOCK_M = WARPS_PER_BLOCK_M * 32;
    constexpr int BLOCK_N = WARPS_PER_BLOCK_N * 32;

    int M = C.h;
    int N = C.w;
    int K = A.w;

    int block_tile_row = blockIdx.y;
    int block_tile_col = blockIdx.x;

    int block_row = block_tile_row * BLOCK_M;
    int block_col = block_tile_col * BLOCK_N;

    if (block_row >= M || block_col >= N)
        return;

    __shared__ half shmem_A[2][BLOCK_M * WMMA_K];
    __shared__ half shmem_B[2][WMMA_K * BLOCK_N];
    __shared__ float shmem_C[BLOCK_M * BLOCK_N];

    int tid = threadIdx.x;
    int warp_id = tid / THREADS_PER_WARP;
    int lane_id = tid % THREADS_PER_WARP;

    if (warp_id >= WARPS_PER_BLOCK)
        return;

    int warp_m = warp_id / WARPS_PER_BLOCK_N;
    int warp_n = warp_id % WARPS_PER_BLOCK_N;

    int warp_row_offset = warp_m * 32;
    int warp_col_offset = warp_n * 32;

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag0;
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag1;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag0;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag1;

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag00;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag01;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag10;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag11;

    wmma::fill_fragment(c_frag00, 0.0f);
    wmma::fill_fragment(c_frag01, 0.0f);
    wmma::fill_fragment(c_frag10, 0.0f);
    wmma::fill_fragment(c_frag11, 0.0f);

    int smem_stage = 0;
    int k0_init = 0;

    for (int idx = tid; idx < BLOCK_M * WMMA_K; idx += THREADS_PER_BLOCK)
    {
        int r = idx / WMMA_K;
        int c = idx % WMMA_K;

        int global_row = block_row + r;
        int global_col = k0_init + c;

        half val = __float2half(0.0f);
        if (global_row < A.h && global_col < A.w)
            val = Index(A, global_row, global_col);

        shmem_A[0][idx] = val;
    }

    for (int idx = tid; idx < WMMA_K * BLOCK_N; idx += THREADS_PER_BLOCK)
    {
        int r = idx / BLOCK_N;
        int c = idx % BLOCK_N;

        int global_row = k0_init + r;
        int global_col = block_col + c;

        half val = __float2half(0.0f);
        if (global_row < B.h && global_col < B.w)
            val = Index(B, global_row, global_col);

        shmem_B[0][idx] = val;
    }

    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += WMMA_K)
    {
        int next_k0 = k0 + WMMA_K;
        int next_stage = smem_stage ^ 1;

        int a_row0 = warp_row_offset;
        int a_row1 = warp_row_offset + WMMA_M;

        half *A_tile0 = shmem_A[smem_stage] + a_row0 * WMMA_K;
        half *A_tile1 = shmem_A[smem_stage] + a_row1 * WMMA_K;

        wmma::load_matrix_sync(a_frag0, A_tile0, WMMA_K);
        wmma::load_matrix_sync(a_frag1, A_tile1, WMMA_K);

        int b_col0 = warp_col_offset;
        int b_col1 = warp_col_offset + WMMA_N;

        half *B_tile0 = shmem_B[smem_stage] + b_col0;
        half *B_tile1 = shmem_B[smem_stage] + b_col1;

        wmma::load_matrix_sync(b_frag0, B_tile0, BLOCK_N);
        wmma::load_matrix_sync(b_frag1, B_tile1, BLOCK_N);

        wmma::mma_sync(c_frag00, a_frag0, b_frag0, c_frag00);
        wmma::mma_sync(c_frag01, a_frag0, b_frag1, c_frag01);
        wmma::mma_sync(c_frag10, a_frag1, b_frag0, c_frag10);
        wmma::mma_sync(c_frag11, a_frag1, b_frag1, c_frag11);

        if (next_k0 < K)
        {
            for (int idx = tid; idx < BLOCK_M * WMMA_K; idx += THREADS_PER_BLOCK)
            {
                int r = idx / WMMA_K;
                int c = idx % WMMA_K;

                int global_row = block_row + r;
                int global_col = next_k0 + c;

                half val = __float2half(0.0f);
                if (global_row < A.h && global_col < A.w)
                    val = Index(A, global_row, global_col);

                shmem_A[next_stage][idx] = val;
            }

            for (int idx = tid; idx < WMMA_K * BLOCK_N; idx += THREADS_PER_BLOCK)
            {
                int r = idx / BLOCK_N;
                int c = idx % BLOCK_N;

                int global_row = next_k0 + r;
                int global_col = block_col + c;

                half val = __float2half(0.0f);
                if (global_row < B.h && global_col < B.w)
                    val = Index(B, global_row, global_col);

                shmem_B[next_stage][idx] = val;
            }
        }

        __syncthreads();

        smem_stage = next_stage;
    }

    int warp_c_row0 = warp_row_offset;
    int warp_c_col0 = warp_col_offset;
    float *C_smem_base = shmem_C + warp_c_row0 * BLOCK_N + warp_c_col0;

    wmma::store_matrix_sync(C_smem_base + 0 * BLOCK_N + 0, c_frag00, BLOCK_N, wmma::mem_row_major);
    wmma::store_matrix_sync(C_smem_base + 0 * BLOCK_N + 16, c_frag01, BLOCK_N, wmma::mem_row_major);
    wmma::store_matrix_sync(C_smem_base + 16 * BLOCK_N + 0, c_frag10, BLOCK_N, wmma::mem_row_major);
    wmma::store_matrix_sync(C_smem_base + 16 * BLOCK_N + 16, c_frag11, BLOCK_N, wmma::mem_row_major);

    __syncthreads();

    for (int idx = tid; idx < BLOCK_M * BLOCK_N; idx += THREADS_PER_BLOCK)
    {
        int r = idx / BLOCK_N;
        int c = idx % BLOCK_N;

        int global_row = block_row + r;
        int global_col = block_col + c;

        if (global_row < M && global_col < N)
        {
            float val = shmem_C[idx];
            Index(C, global_row, global_col) = val;
        }
    }
}

inline void op_mm_wmma(const Tensor<half> &A,
                       const Tensor<half> &B,
                       Tensor<float> &C)
{
    ensure_mm_shape_device(A, B, C);

    constexpr int BLOCK_M = 64;
    constexpr int BLOCK_N = 64;
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int THREADS_PER_WARP = 32;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * THREADS_PER_WARP;

    dim3 blockDim(THREADS_PER_BLOCK, 1, 1);
    dim3 gridDim(ceil_div(C.w, BLOCK_N),
                 ceil_div(C.h, BLOCK_M),
                 1);

    op_mm_wmma_kernel_multiwarp<<<gridDim, blockDim>>>(A, B, C);
    CUDA_OK(cudaGetLastError());
}

inline void op_mm(const Tensor<half> &A,
                  const Tensor<half> &B,
                  Tensor<float> &C)
{
    op_mm_wmma(A, B, C);
}
