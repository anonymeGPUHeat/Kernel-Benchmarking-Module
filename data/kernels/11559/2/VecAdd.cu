#include "includes.h"
__global__ void VecAdd(float* A, float *B, float *C)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int idx = threadIdx.x;
C[idx] = A[idx] + B[idx];

  }
}