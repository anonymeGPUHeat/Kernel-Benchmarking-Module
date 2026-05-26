#include "includes.h"
__global__ void mul_by_veff_real_real_gpu_kernel(int nr__, double* buf__, double const* veff__)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = blockDim.x * blockIdx.x + threadIdx.x;
if (i < nr__) {
buf__[i] *= veff__[i];
}

  }
}