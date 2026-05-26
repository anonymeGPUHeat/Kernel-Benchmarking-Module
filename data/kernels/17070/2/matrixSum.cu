#include "includes.h"
__global__ void matrixSum(int* a, int* b, int* c, int size)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

// printf("ERROR en global\n");
int pos = threadIdx.x;
if (pos < size * size) {
c[pos] = a[pos] + b[pos];
}

  }
}