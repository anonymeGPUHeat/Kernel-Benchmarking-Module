#include "includes.h"
#define CONSTANT_MEMORY_SIZE 100
__constant__ float constantMemoryData[CONSTANT_MEMORY_SIZE];

extern "C"
__global__ void constantMemoryKernel(float* array, int size)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int index = blockIdx.x * blockDim.x + threadIdx.x;
if (index < size && index < CONSTANT_MEMORY_SIZE) {
array[index] = constantMemoryData[index];
}

  }
}