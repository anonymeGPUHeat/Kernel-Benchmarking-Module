#include "includes.h"
__global__ void Add(int *a, int *b, int *c)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int tid = threadIdx.x;

if (tid < N)
c[tid] = a[tid] + b[tid];

  }
}