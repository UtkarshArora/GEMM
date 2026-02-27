RUNNING THE CODE:

To run the code, request for A100 GPU since this code is only optimized for A100 GPU.

cd to src/ops

To check the specific optimization, change the imports in bench_mm.cu, in this particular line:

#include "op_mm.cuh" // adjust this path to run the different op_mm\* files

compile using this command: nvcc -arch=sm_80 -O3 bench_mm.cu -o bench_mm

run using ./bench_mm and pass in the values for M, K and N
