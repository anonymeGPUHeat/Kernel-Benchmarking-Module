#include "includes.h"
__global__ void GPU_vector_add(int* left, int* right, int* result)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

const int idx = blockIdx.x * blockDim.x + threadIdx.x;
result[idx] = left[idx] + right[idx];

  }
}