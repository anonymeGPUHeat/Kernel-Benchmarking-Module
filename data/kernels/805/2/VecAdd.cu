#include "includes.h"
__global__ void VecAdd(int *a, int *b, int *c, int n) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = blockIdx.x * blockDim.x + threadIdx.x;
if(i < n) {
c[i] = a[i] + b[i];
}

  }
}