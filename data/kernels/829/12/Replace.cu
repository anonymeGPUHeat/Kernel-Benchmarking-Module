#include "includes.h"
__global__ void Replace(float *WHAT , float *WHERE)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {


int idx = threadIdx.x + blockIdx.x*blockDim.x;
WHERE[idx] = WHAT[idx];


  }
}