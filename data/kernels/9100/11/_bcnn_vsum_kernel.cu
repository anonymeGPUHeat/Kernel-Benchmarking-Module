#include "includes.h"
__global__ void _bcnn_vsum_kernel(int n, float *x, float *sum)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = (blockIdx.x + blockIdx.y * gridDim.x) * blockDim.x + threadIdx.x;
if (i < n)
*sum += x[i];

  }
}