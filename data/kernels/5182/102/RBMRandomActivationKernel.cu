#include "includes.h"
__device__ float activateRandomly(float probability, float random)
{
return random < probability;
}
__global__ void RBMRandomActivationKernel( float					*outputPtr, float					*randomPtr, int						size )
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {


int i = blockDim.x * blockIdx.y * gridDim.x	//rows preceeding current row in grid
+ blockDim.x * blockIdx.x				//blocks preceeding current block
+ threadIdx.x;

if (i < size)
{
outputPtr[i] = activateRandomly(outputPtr[i], randomPtr[i]);
}

  }
}