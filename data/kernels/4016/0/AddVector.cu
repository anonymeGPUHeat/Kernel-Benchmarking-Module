#include "includes.h"

/* kernel.cu */




__global__ void AddVector( int vecSize, const float* vecA, const float* vecB, float* vecC)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = blockDim.x * blockIdx.x + threadIdx.x;

if (i < vecSize)
vecC[i] = vecA[i] + vecB[i];

  }
}