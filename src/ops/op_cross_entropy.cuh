#pragma once
#include "utils/tensor.cuh"

// CUDA kernel for cross-entropy loss and its gradient
template <typename T, typename S>
__global__ void cross_entropy_kernel(Tensor<T> logits, Tensor<S> targets, Tensor<T> d_logits, T *total_loss)
{
    int row_index = blockIdx.x;
    int thread_id = threadIdx.x;
    int block_size = blockDim.x;

    extern __shared__ T shared_mem[]; // shared memory allocation for faster access

    T thread_max = -1e20f; // find maxiumum value in the row
    for (int j = thread_id; j < logits.w; j += block_size)
    {
        thread_max = fmaxf(thread_max, Index(logits, row_index, j));
    }
    shared_mem[thread_id] = thread_max;
    __syncthreads();
    for (int s = block_size / 2; s > 0; s >>= 1)
    {
        if (thread_id < s)
            shared_mem[thread_id] = fmaxf(shared_mem[thread_id], shared_mem[thread_id + s]);
        __syncthreads();
    }
    T maximum_logit = shared_mem[0];
    __syncthreads();

    T thread_sum_of_exponential = 0.0f;
    for (int j = thread_id; j < logits.w; j += block_size)
    {
        thread_sum_of_exponential += expf(Index(logits, row_index, j) - maximum_logit);
    }
    shared_mem[thread_id] = thread_sum_of_exponential;
    __syncthreads();
    for (int s = block_size / 2; s > 0; s >>= 1)
    {
        if (thread_id < s)
            shared_mem[thread_id] += shared_mem[thread_id + s];
        __syncthreads();
    }
    T sum_of_exponential = shared_mem[0];
    __syncthreads();
    // cross entropy loss calculation
    if (thread_id == 0)
    {
        S target_label = Index(targets, row_index, 0);
        T target_logit = Index(logits, row_index, target_label);
        T loss = -(target_logit - maximum_logit - logf(sum_of_exponential));
        atomicAdd(total_loss, loss);
    }

    // Gradient calculation
    float batch_size_float = (float)logits.h;
    S target_label = Index(targets, row_index, 0);
    for (int j = thread_id; j < logits.w; j += block_size)
    {
        T softmax_p = expf(Index(logits, row_index, j) - maximum_logit) / sum_of_exponential;
        T y = (j == target_label) ? 1.0f : 0.0f;
        Index(d_logits, row_index, j) = (softmax_p - y) / batch_size_float;
    }
}

template <typename T, typename S>
T op_cross_entropy_loss(const Tensor<T> &logits, const Tensor<S> &targets,
                        Tensor<T> &d_logits)
{
    if (logits.h != d_logits.h || logits.w != d_logits.w)
    {
        throw std::runtime_error("op_cross_entropy_loss: d_logits shape mismatch");
    }
    if (targets.h != logits.h || targets.w != 1)
    {
        throw std::runtime_error("op_cross_entropy_loss: targets shape mismatch");
    }
    if (logits.on_device != d_logits.on_device || logits.on_device != targets.on_device)
    {
        throw std::runtime_error("op_cross_entropy_loss: device mismatch");
    }

    T *d_total_loss;
    CUDA_OK(cudaMalloc(&d_total_loss, sizeof(T)));
    CUDA_OK(cudaMemset(d_total_loss, 0, sizeof(T)));

    int batch_size = logits.h;
    int num_classes = logits.w;

    int block_size = 256;
    if (num_classes < block_size)
    {
        int p2 = 1;
        while (p2 < num_classes)
            p2 <<= 1;
        block_size = p2;
    }
    if (block_size > 1024)
        block_size = 1024;
    block_size = 1024;

    dim3 gridDim(batch_size);
    dim3 blockDim(block_size);
    size_t shared_mem_size = block_size * sizeof(T);

    cross_entropy_kernel<<<gridDim, blockDim, shared_mem_size>>>(logits, targets, d_logits, d_total_loss);
    CUDA_OK(cudaGetLastError());

    T h_total_loss;
    CUDA_OK(cudaMemcpy(&h_total_loss, d_total_loss, sizeof(T), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaFree(d_total_loss));

    return h_total_loss / batch_size;
}