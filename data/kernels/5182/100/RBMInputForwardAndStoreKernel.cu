#include "includes.h"
__global__ void RBMInputForwardAndStoreKernel( float *inputPtr, float *outputPtr, float *biasPtr, float *storePtr, bool applyBias, int thisLayerSize )
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

// i: current neuron id
int i = blockDim.x * blockIdx.y * gridDim.x	//rows preceeding current row in grid
+ blockDim.x * blockIdx.x				//blocks preceeding current block
+ threadIdx.x;

if (i < thisLayerSize)
{
float result = inputPtr[i];
if (applyBias)
result += biasPtr[i];
outputPtr[i] = result;
storePtr[i] = result;
}

  }
}