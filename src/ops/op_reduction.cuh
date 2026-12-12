#pragma once

#include "utils/tensor.cuh"

template <typename T, typename IT>
class MaxAccumFunc
{
public:
    __host__ __device__ void operator()(const T &x, const IT &ind_x, T &accum, IT &ind_accum)
    {
        if (x > accum)
        {
            accum = x;
            ind_accum = ind_x;
        }
    }
};

template <typename T, typename IT>
class SumAccumFunc
{
public:
    __host__ __device__ void operator()(const T &x, const IT &ind_x, T &accum, IT &ind_accum)
    {
        accum += x;
    }
};

template <typename OpFunc, typename T, typename IT>
__global__ void op_reduction_kernel_colwise(OpFunc f, Tensor<T> in, Tensor<T> out, Tensor<IT> out_index, bool get_index)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < in.h)
    {
        T accum = Index(in, i, 0);
        IT accum_ind = 0;

        for (int j = 1; j < in.w; j++)
        {
            f(Index(in, i, j), j, accum, accum_ind);
        }

        if (get_index)
        {
            Index(out_index, i, 0) = accum_ind;
        }
        else
        {
            Index(out, i, 0) = accum;
        }
    }
}

template <typename OpFunc, typename T, typename IT>
__global__ void op_reduction_kernel_rowwise(OpFunc f, Tensor<T> in, Tensor<T> out, Tensor<IT> out_index, bool get_index)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < in.w)
    {
        T accum = Index(in, 0, j);
        IT accum_ind = 0;
        for (int i = 1; i < in.h; i++)
        {
            f(Index(in, i, j), i, accum, accum_ind);
        }

        if (get_index)
        {
            Index(out_index, 0, j) = accum_ind;
        }
        else
        {
            Index(out, 0, j) = accum;
        }
    }
}

template <typename OpFunc, typename T, typename IT>
void op_reduction_gpu(OpFunc f, const Tensor<T> &in, Tensor<T> &out, Tensor<IT> &out_index, bool get_index)
{
    int out_h = get_index ? out_index.h : out.h;

    if (in.h > out_h)
    {
        dim3 blockDim(256);
        dim3 gridDim((in.w + blockDim.x - 1) / blockDim.x);
        op_reduction_kernel_rowwise<<<gridDim, blockDim>>>(f, in, out, out_index, get_index);
    }
    else
    {
        dim3 blockDim(256);
        dim3 gridDim((in.h + blockDim.x - 1) / blockDim.x);
        op_reduction_kernel_colwise<<<gridDim, blockDim>>>(f, in, out, out_index, get_index);
    }
}

template <typename OpFunc, typename T, typename IT>
void op_reduction_cpu_rowwise(OpFunc f, const Tensor<T> &in, Tensor<T> &out, Tensor<IT> &out_index, bool get_index = false)
{
    for (int j = 0; j < in.w; j++)
    {
        IT accum_ind = 0;
        T accum = Index(in, 0, j);
        for (int i = 1; i < in.h; i++)
        {
            f(Index(in, i, j), i, accum, accum_ind);
        }
        if (get_index)
            Index(out_index, 0, j) = accum_ind;
        else
            Index(out, 0, j) = accum;
    }
}

template <typename OpFunc, typename T, typename IT>
void op_reduction_cpu_colwise(OpFunc f, const Tensor<T> &in, Tensor<T> &out, Tensor<IT> &out_index, bool get_index = false)
{

    for (int i = 0; i < in.h; i++)
    {
        IT accum_ind = 0;
        T accum = Index(in, i, 0);
        for (int j = 1; j < in.w; j++)
        {
            f(Index(in, i, j), j, accum, accum_ind);
        }
        if (get_index)
            Index(out_index, i, 0) = accum_ind;
        else
            Index(out, i, 0) = accum;
    }
}

template <typename OpFunc, typename T, typename IT>
void op_reduction_cpu(OpFunc f, const Tensor<T> &in, Tensor<T> &out, Tensor<IT> &out_index, bool get_index = false)
{
    int out_h = get_index ? out_index.h : out.h;
    if (in.h > out_h)
        op_reduction_cpu_rowwise(f, in, out, out_index, get_index);
    else
        op_reduction_cpu_colwise(f, in, out, out_index, get_index);
}

template <typename AT, typename OT>
static void ensure_reduction_shape_device(const Tensor<AT> &a, const Tensor<OT> &out)
{
    if (a.on_device != out.on_device)
    {
        throw std::runtime_error("ensure_reduction_shape_device2: device mismatch");
    }

    if (a.w == out.w && out.h == 1)
    {
    }
    else if (a.h == out.h && out.w == 1)
    {
    }
    else
    {
        throw std::runtime_error("ensure_reduction_shape_device2: output shape mismatch");
    }
}

template <typename T>
void op_sum(const Tensor<T> &in, Tensor<T> &out)
{
    Tensor<int> out_index;
    SumAccumFunc<T, int> f;
    ensure_reduction_shape_device(in, out);
    if (in.on_device)
    {
        op_reduction_gpu(f, in, out, out_index, false);
    }
    else
    {
        op_reduction_cpu(f, in, out, out_index, false);
    }
}

template <typename T, typename IT>
void op_argmax(const Tensor<T> &in, Tensor<IT> &out_index)
{
    Tensor<T> out;
    MaxAccumFunc<T, IT> f;
    ensure_reduction_shape_device(in, out_index);
    if (in.on_device)
    {
        op_reduction_gpu(f, in, out, out_index, true);
    }
    else
    {
        op_reduction_cpu(f, in, out, out_index, true);
    }
}