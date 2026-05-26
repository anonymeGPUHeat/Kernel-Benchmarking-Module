#include "includes.h"
__global__ void TemporalConvolutionTBC_fp_bias( float* output_features, float* bias, int output_stride, int rows) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int x = blockIdx.x * 32 + threadIdx.x;
float b = bias[x];
for (int row = blockIdx.y; row < rows; row += gridDim.y) {
output_features[row * output_stride + x] = b;
}

  }
}