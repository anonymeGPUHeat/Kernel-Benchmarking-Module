#include "includes.h"
__global__ void ReturnFloat( float *sum, float *out, const float *pIn )
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

out[threadIdx.x] = atomicAdd( &out[threadIdx.x], pIn[threadIdx.x] );

  }
}