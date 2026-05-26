#include "includes.h"
__global__ void MatrixTranspose(const float *A_elements, float *B_elements, const int A_width, const int A_height)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int strideRow = blockDim.y * gridDim.y;
int strideCol = blockDim.x * gridDim.x;

for(int row = blockIdx.y * blockDim.y + threadIdx.y; row < A_width; row += strideRow)
for(int col = blockIdx.x * blockDim.x + threadIdx.x; col < A_height; col += strideCol)
{
B_elements[row * A_height + col] = A_elements[col * A_width + row];
}

  }
}