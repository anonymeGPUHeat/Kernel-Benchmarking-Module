#include "includes.h"
__global__ void constantArray ( const int n, const float c, float *a ) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = threadIdx.x + blockDim.x * blockIdx.x;
if ( i < n ) {
a[i] = c;
}

  }
}