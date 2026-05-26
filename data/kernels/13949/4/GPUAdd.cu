#include "includes.h"
__global__  void GPUAdd(float *array1, float *array2, float *result, int WIDTH)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = blockDim.x * blockIdx.x + threadIdx.x;
result[i] = array1[i] + array2[i];

  }
}