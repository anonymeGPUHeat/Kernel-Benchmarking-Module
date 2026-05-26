#include "includes.h"

__global__ void copyGlobalRow(float *in, float *out, const int nx, const int ny)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

unsigned int i = threadIdx.x+blockDim.x*blockIdx.x;
unsigned int j = threadIdx.y+blockDim.y*blockIdx.y;

if (i<nx && j<ny)
{
out[j*nx+i] = in[j*nx+i];
}

  }
}