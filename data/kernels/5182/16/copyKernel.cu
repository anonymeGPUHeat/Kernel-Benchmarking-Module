#include "includes.h"
__global__ void copyKernel(float* from, float* to, int size)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int threadId = blockDim.x*blockIdx.y*gridDim.x
+ blockDim.x*blockIdx.x
+ threadIdx.x;

if(threadId < size)
{
to[threadId] = from[threadId];
}

  }
}