#include "includes.h"
__global__ void abs_kerneld(double *v, int n) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int x(threadIdx.x + blockDim.x * blockIdx.x);
if (x >= n) return;

v[x] = ::abs(v[x]);

  }
}