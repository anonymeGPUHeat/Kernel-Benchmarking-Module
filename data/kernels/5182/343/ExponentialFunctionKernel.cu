#include "includes.h"
__global__ void ExponentialFunctionKernel(float exponent, float* input, float* output, int size)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int id = blockDim.x * blockIdx.y * gridDim.x
+ blockDim.x * blockIdx.x
+ threadIdx.x;

if (id < size)
{
output[id] = pow(input[id], exponent);
}

  }
}