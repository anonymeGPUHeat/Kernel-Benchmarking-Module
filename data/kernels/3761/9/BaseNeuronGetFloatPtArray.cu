#include "includes.h"
__global__ void BaseNeuronGetFloatPtArray(float *arr1, float *arr2, int *pos, int n_elem, int step1, int step2)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int array_idx = threadIdx.x + blockIdx.x * blockDim.x;
if (array_idx<n_elem) {
arr2[array_idx*step2] = arr1[pos[array_idx]*step1];
}

  }
}