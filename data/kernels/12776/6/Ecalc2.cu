#include "includes.h"
__global__ void Ecalc2(float* out, const float* label)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = blockDim.x*blockIdx.x + threadIdx.x; //10 * Data.count
out[i] = label[i] - out[i];

  }
}