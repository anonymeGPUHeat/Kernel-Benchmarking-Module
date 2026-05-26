#include "includes.h"
__global__ void BackwardCrossEntropy(float *output, float *labels, int nColsOutput, float *dOutput)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int col = blockIdx.x;

dOutput[col] = (labels[col] / output[col] - (1 - labels[col]) /
(1 - output[col])) * -1;

  }
}