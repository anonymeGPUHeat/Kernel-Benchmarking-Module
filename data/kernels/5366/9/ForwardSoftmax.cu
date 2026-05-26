#include "includes.h"
__global__ void ForwardSoftmax(float *Z, int nColsZ, float *sumExp, float *A)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int row = threadIdx.x;
int col = blockIdx.x;

atomicAdd(&sumExp[col], exp(Z[row * nColsZ + col]));

__syncthreads();

A[row * nColsZ + col] = exp(Z[row * nColsZ + col]) / sumExp[col];

  }
}