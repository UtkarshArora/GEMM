#pragma once

#include "../utils/check_error.cuh"
#include "../utils/tensor.cuh"

#include <cuda_fp16.h>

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
