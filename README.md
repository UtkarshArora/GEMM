# FP16 Tensor Core GEMM on the A100

Hand-written CUDA C++ matrix multiply kernels, built up step by step from a tiled FP32 kernel to multi-warp FP16 kernels that use the A100's Tensor Cores through the WMMA API.

**Best result:** 28,871 GFLOPS on 4096 x 4096 matrices, a **6.6x speedup over my own tiled FP32 kernel**. This is a comparison against my own baseline, not against cuBLAS or CUTLASS.

## Why

Matrix multiply is most of the compute in a neural network. The goal was to see how much of the A100's Tensor Core throughput a hand-written kernel can reach, and which optimizations actually pay off.

## Kernel variants

All variants live in `src/ops/`. Each file defines `op_mm`, so you pick one by changing a single include in `bench_mm.cu`.

| File | What changes |
| :-- | :-- |
| `op_mm_opt0_tiled.cuh` | FP32 baseline: 16 x 16 shared-memory tiling |
| `op_mm_wmma.cuh` | First Tensor Core version: one warp computes one 16 x 16 tile with `wmma::mma_sync` (FP16 inputs, FP32 accumulate) |
| `op_mm_opt1_wmma_multiwarp.cuh` | 4 warps per block (2 x 2), each warp owns a 32 x 32 output tile made of 2 x 2 WMMA fragments, so each loaded tile is reused more |
| `op_mm_opt2_wmma_multiwarp_vec.cuh` | Same layout, with vectorized `half2` loads from global to shared memory |
| `op_mm_opt2_wmma_multiwarp_doublebuf.cuh` | Same layout, with double-buffered shared memory so the next tile loads while the current one computes |
| `op_mm.cuh` | The version the benchmark includes by default |

One finding worth noting: double buffering did not help at these sizes. It made the kernel slower, so it is kept here only for comparison.

## How it is measured

`bench_mm.cu` runs each kernel once to warm up, then times 50 calls with CUDA events and reports the average. For every Tensor Core run it also:

- runs the FP32 kernel on the same inputs and reports its time and GFLOPS
- reports the speedup of the Tensor Core kernel over FP32
- reports the maximum absolute difference between the two outputs, as a correctness check

GFLOPS are computed as `2 * M * N * K / time`.

## Run it

Needs an NVIDIA A100 (compute capability 8.0) and CUDA 12. I ran it on NYU's HPC cluster through Slurm.

```bash
cd src/ops
# pick a variant by editing the include in bench_mm.cu:
#   #include "op_mm.cuh"
nvcc -arch=sm_80 -O3 bench_mm.cu -o bench_mm
echo "4096 4096 4096" | ./bench_mm     # M K N
```

Example output format:

```
Float kernel:      <ms> ms, <GFLOPs> GFLOPs
TensorCore kernel: <ms> ms, <GFLOPs> GFLOPs
Speedup (float / TC): <x>x
Max |C_float - C_tc| = <diff>
```

## Layout

```
src/ops/       matmul variants, benchmark, and other tensor ops (elementwise, reduction, cross-entropy)
src/utils/     Tensor class and CUDA error checking
src/test.cu    unit tests for the tensor ops
```

## Limits

- Tuned for square, large matrices on the A100 only.
- Tensor Core kernels use FP16 inputs, so results differ slightly from FP32 (the benchmark prints by how much).
- No comparison with cuBLAS yet. Adding one is the obvious next step.
