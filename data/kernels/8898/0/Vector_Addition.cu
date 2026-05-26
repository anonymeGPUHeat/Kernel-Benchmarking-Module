#include "includes.h"
extern "C" {
}
__global__ void Vector_Addition(int *a, int *b, int *c)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int tid = blockIdx.x;
if (tid < 100)
c[tid] = a[tid] + b[tid];

  }
}