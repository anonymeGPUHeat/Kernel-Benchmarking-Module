#include "includes.h"
__global__ void Ecalc2(float* out, const float* label)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = threadIdx.x;                         //4
//int j = blockDim.y*blockIdx.y + threadIdx.y; //Data.count

out[i] = label[i] - out[i];

  }
}