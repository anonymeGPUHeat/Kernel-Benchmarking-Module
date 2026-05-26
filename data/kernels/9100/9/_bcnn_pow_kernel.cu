#include "includes.h"
__global__ void _bcnn_pow_kernel(int n, float *x, float a, float *y)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = (blockIdx.x + blockIdx.y * gridDim.x) * blockDim.x + threadIdx.x;
if (i < n)
y[i] = pow(x[i], a);

  }
}