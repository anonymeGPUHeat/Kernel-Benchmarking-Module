#include "includes.h"
__global__ void CoalescedKernel(int *x, int *y, int *z, int *sum)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int idx = blockIdx.x * blockDim.x + threadIdx.x;

sum[idx] = 0;
sum[idx] += x[idx] * x[idx];
sum[idx] += y[idx] * y[idx];
sum[idx] += z[idx] * z[idx];

  }
}