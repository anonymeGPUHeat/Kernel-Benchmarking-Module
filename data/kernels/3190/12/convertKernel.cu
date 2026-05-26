#include "includes.h"
__global__ void convertKernel(short* idata, float* odata, int size)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int tidx = threadIdx.x + blockIdx.x*blockDim.x;
if(tidx < size)
odata[tidx] = (float)idata[tidx];

  }
}