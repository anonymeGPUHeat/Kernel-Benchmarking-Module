#include "includes.h"
__global__ void PD_ZC_GPU_KERNEL(float *d_input, float *d_output, int maxTaps, int nTimesamples, int nLoops)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int x_r, y_r, x_w, y_w;
int Elements_per_block = PD_NTHREADS * PD_NWINDOWS;

//read
y_r = ( blockIdx.y * blockDim.y + threadIdx.y ) * nTimesamples;
x_r = ( blockIdx.x + 1 ) * Elements_per_block + threadIdx.x;

//write
y_w = ( blockIdx.y * blockDim.y + threadIdx.y ) * ( maxTaps - 1 ) * gridDim.x;
x_w = blockIdx.x * ( maxTaps - 1 ) + threadIdx.x;

for (int f = 0; f < nLoops; f++)
{
if (x_r < nTimesamples && threadIdx.x < ( maxTaps - 1 ))
{
d_output[x_w + y_w + f * WARP] = d_input[x_r + y_r + f * WARP];
}
}

  }
}