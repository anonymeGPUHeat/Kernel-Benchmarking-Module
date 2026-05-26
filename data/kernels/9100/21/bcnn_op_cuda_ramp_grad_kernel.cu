#include "includes.h"
__global__ void bcnn_op_cuda_ramp_grad_kernel(int n, float *x, float *dx)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = (blockIdx.x + blockIdx.y * gridDim.x) * blockDim.x + threadIdx.x;
if (i < n) {
dx[i] *= ((float)(x[i] > 0) + 0.1f);
}
return;

  }
}