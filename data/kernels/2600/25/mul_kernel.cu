#include "includes.h"

extern "C" {
}


__global__ void mul_kernel(int N, float *X, int INCX, float *Y, int INCY)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = (blockIdx.x + blockIdx.y*gridDim.x) * blockDim.x + threadIdx.x;
if(i < N) Y[i*INCY] *= X[i*INCX];

  }
}