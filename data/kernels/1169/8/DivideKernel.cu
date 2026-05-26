#include "includes.h"
__global__ void DivideKernel ( float *d_dst, unsigned short *d_denom ) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

const int idx = blockIdx.x;
d_dst[idx] /= d_denom[idx];

  }
}