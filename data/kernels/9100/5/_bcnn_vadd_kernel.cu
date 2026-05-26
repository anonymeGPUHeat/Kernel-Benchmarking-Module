#include "includes.h"
__global__ void _bcnn_vadd_kernel(int n, float *a, float *b, float *y)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = (blockIdx.x + blockIdx.y * gridDim.x) * blockDim.x + threadIdx.x;
if (i < n)
y[i] = a[i] + b[i];

  }
}