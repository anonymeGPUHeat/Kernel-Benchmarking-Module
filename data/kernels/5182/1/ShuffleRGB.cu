#include "includes.h"
//#define _SIZE_T_DEFINED


extern "C"
{
}
__global__ void ShuffleRGB(float* input, float* output, int size)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int id = blockDim.x * blockIdx.y * gridDim.x
+ blockDim.x * blockIdx.x
+ threadIdx.x;

if (id < size)
{
//int index = id / 3 + (id % 3) * (size / 3);
output[id / 3 + (id % 3) * (size / 3)] = input[id];
}

  }
}