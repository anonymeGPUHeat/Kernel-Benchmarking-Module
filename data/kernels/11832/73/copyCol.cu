#include "includes.h"
__global__ void copyCol(float *out, float *in, const int nx, const int ny)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

unsigned int ix = blockDim.x * blockIdx.x + threadIdx.x;
unsigned int iy = blockDim.y * blockIdx.y + threadIdx.y;

if (ix < nx && iy < ny)
{
out[ix * ny + iy] = in[ix * ny + iy];
}

  }
}