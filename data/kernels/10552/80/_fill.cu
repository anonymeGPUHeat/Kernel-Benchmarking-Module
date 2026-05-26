#include "includes.h"
__global__ void _fill(int n, float val, float *x) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = threadIdx.x + blockIdx.x * blockDim.x;
while (i < n) {
x[i] = val;
i += blockDim.x * gridDim.x;
}

  }
}