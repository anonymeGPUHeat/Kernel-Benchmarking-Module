#include "includes.h"
__global__ void SumCentroids(float* delta, float* sumDelta, int numOfCentroids, int numOfElements)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int id = blockDim.x * blockIdx.y * gridDim.x
+ blockDim.x * blockIdx.x
+ threadIdx.x;

if (id < numOfCentroids * NUM_SUMS)
{
float sum = 0;

for (int i = 0; i < numOfElements; i++)
{
sum += delta[numOfElements * id + i];
}

sumDelta[id] = sum;
}

  }
}