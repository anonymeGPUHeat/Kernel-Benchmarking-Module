#include "includes.h"
__global__ void __linComb(float *X, float wx, float *Y, float wy, float *Z, int len) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int ip = threadIdx.x + blockDim.x * (blockIdx.x + gridDim.x * blockIdx.y);
for (int i = ip; i < len; i += blockDim.x * gridDim.x * gridDim.y) {
Z[i] = X[i]*wx + Y[i]*wy;
}

  }
}