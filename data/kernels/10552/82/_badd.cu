#include "includes.h"
__global__ void _badd(int nrows, int ncols, float *y, float *b) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = threadIdx.x + blockIdx.x * blockDim.x;
int n = nrows * ncols;
while (i < n) {
y[i] += b[i % nrows];
i += blockDim.x * gridDim.x;
}

  }
}