#include "includes.h"
__global__ void constrain_min_max_kernel(int N, float MIN, float MAX, float *X, int INCX)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = (blockIdx.x + blockIdx.y*gridDim.x) * blockDim.x + threadIdx.x;
if (i < N) X[i*INCX] = fminf(MAX, fmaxf(MIN, X[i*INCX]));

  }
}