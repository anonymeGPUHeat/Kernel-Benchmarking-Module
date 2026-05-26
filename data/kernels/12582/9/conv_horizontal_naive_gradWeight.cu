#include "includes.h"
__global__ void conv_horizontal_naive_gradWeight(const int n, float *y, const float *x, const int kL, const int iC)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < n; i += blockDim.x*gridDim.x) {
y[i] = x[(i/kL)*kL*iC + i];
}

  }
}