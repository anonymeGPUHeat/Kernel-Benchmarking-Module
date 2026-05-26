#include "includes.h"
extern "C"

__global__ void mul_double(int n, double *a, double *b, double *sum)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i<n)
{
sum[i] = a[i] * b[i];
}


  }
}