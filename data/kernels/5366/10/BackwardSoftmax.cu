#include "includes.h"
__global__ void BackwardSoftmax(float *A, float *dA, int nColsdZ, float *dZ)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int row = threadIdx.x;
int col = blockIdx.x;

dZ[row * nColsdZ + col] = dA[row * nColsdZ + col] * A[row * nColsdZ + col] *
(1 - A[row * nColsdZ + col]);

  }
}