#include "includes.h"
__global__ void copyCol(int *in, int *out, const int nx, const int ny)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

// set thread id.
unsigned int ix = threadIdx.x + blockIdx.x * blockDim.x;
unsigned int iy = threadIdx.y + blockIdx.y * blockDim.y;

if (ix < nx && iy < ny)
{
out[ix * ny + iy] = in[ix * ny + iy];
}

  }
}