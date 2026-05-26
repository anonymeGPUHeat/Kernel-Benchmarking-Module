#include "includes.h"
__global__ void Sum(float * A, float  *B, float *C, int size) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int id = blockDim.x*blockIdx.y*gridDim.x + blockDim.x*blockIdx.x + threadIdx.x;
if (id < size) {
C[id] = A[id] + B[id];
}

  }
}