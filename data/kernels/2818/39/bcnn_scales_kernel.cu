#include "includes.h"
__global__ void bcnn_scales_kernel(float *output, float *biases, int n, int size) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int offset = blockIdx.x * blockDim.x + threadIdx.x;
int filter = blockIdx.y;
int batch = blockIdx.z;

if (offset < size) {
output[(batch * n + filter) * size + offset] *= biases[filter];
}

  }
}