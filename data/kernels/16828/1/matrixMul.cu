#include "includes.h"
__global__ void matrixMul(int *a, int *b, int *c, int ROW, int COLUMNS, int temp)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int row = blockIdx.y * blockDim.y + threadIdx.y;
int col = blockIdx.x * blockDim.x + threadIdx.x;
int sum = 0;
if( col < COLUMNS && row < ROW)
{
for(int i = 0; i < temp; i++)
{
sum += a[row * temp + i] * b[i * COLUMNS + col];
}
c[row * COLUMNS + col] = sum;
}



  }
}