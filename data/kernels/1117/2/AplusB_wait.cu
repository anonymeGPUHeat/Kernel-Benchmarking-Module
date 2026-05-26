#include "includes.h"
__device__ int f () { return 21; }
__global__ void AplusB_wait(int *ret, int a, int N, clock_t sleepInterval)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

clock_t start = clock64();
while ( clock64() < start + sleepInterval ) { }
size_t gindex = threadIdx.x + blockIdx.x * blockDim.x;
if ( gindex < N ) // Only change the needed.
ret[gindex] = a + gindex;

  }
}