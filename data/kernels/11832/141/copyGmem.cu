#include "includes.h"
__global__ void copyGmem(float *out, float *in, const int nx, const int ny)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

// matrix coordinate (ix,iy)
unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;

// transpose with boundary test
if (ix < nx && iy < ny)
{
out[iy * nx + ix] = in[iy * nx + ix];
}

  }
}