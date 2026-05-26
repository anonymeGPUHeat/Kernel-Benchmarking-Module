#include "includes.h"
__global__ void Copy3DKernel ( const unsigned short *d_src, float *d_dst, float min_intensity, const int width, const int height, const int depth ) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

const int baseX = blockIdx.x * blockDim.x + threadIdx.x;
const int baseY = blockIdx.y * blockDim.y + threadIdx.y;
const int baseZ = blockIdx.z * blockDim.z + threadIdx.z;

const int idx = (baseZ * height + baseY) * width + baseX;
const float intensity = (float)d_src[idx];
d_dst[idx] = (intensity >= min_intensity) ? intensity : 0;

  }
}