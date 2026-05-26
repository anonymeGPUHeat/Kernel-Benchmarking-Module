#include "includes.h"
__global__ void ForwardSigmoid(float* Z, int nRowsZ, int nColsZ, float* A)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int index = blockIdx.x * blockDim.x + threadIdx.x;

if (index < nRowsZ * nColsZ)
{
A[index] = 1 / (1 + exp(-Z[index]));
}

  }
}