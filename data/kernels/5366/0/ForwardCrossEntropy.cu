#include "includes.h"
__global__ void ForwardCrossEntropy(float *output, float *labels, int nColsOutput, float *loss)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int col = blockIdx.x;

float temp = -(labels[col] * logf(output[col]) + logf(1 - output[col])
* (1 - labels[col]));
atomicAdd(loss, temp);

  }
}