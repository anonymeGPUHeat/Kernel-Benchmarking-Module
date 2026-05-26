#include "includes.h"
__global__ void AddIntegers(int *arr1, int *arr2, int num_elements)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int id = blockIdx.x * blockDim.x + threadIdx.x;
if (id < num_elements)
{
arr1[id] += arr2[id];
}

  }
}