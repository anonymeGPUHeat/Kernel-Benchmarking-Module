#include "includes.h"
__global__ void Return64( unsigned long long *sum, unsigned long long *out, const unsigned long long *pIn )
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

out[threadIdx.x] = atomicAdd( &sum[threadIdx.x], *pIn );

  }
}