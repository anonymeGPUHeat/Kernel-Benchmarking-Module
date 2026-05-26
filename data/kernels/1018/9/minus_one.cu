#include "includes.h"
__global__ void minus_one(float *matrix, unsigned int *indices, unsigned int row, unsigned int col) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int index = blockIdx.x * blockDim.x + threadIdx.x;
if (index < row)
matrix[index * col + indices[index]] -= 1;

  }
}