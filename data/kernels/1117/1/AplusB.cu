#include "includes.h"
__device__ int f () { return 21; }
__global__ void AplusB(int *ret, int a, int N)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

size_t gindex = threadIdx.x + blockIdx.x * blockDim.x;
if ( gindex < N ) // Only change the needed.
ret[gindex] = a + gindex;

  }
}