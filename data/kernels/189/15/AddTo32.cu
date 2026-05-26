#include "includes.h"
__global__ void AddTo32( int *sum, int *out, const int *pIn )
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

(void) atomicAdd( &out[threadIdx.x], *pIn );

  }
}