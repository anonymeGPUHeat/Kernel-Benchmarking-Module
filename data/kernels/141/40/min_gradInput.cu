#include "includes.h"
__global__ void min_gradInput(float *input, float *output, float *indices, long nrows, long ncols)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

// output offset:
long o = threadIdx.x + blockDim.x * blockIdx.x;
if (o >= nrows) return;

// input offset:
long i = o * ncols;

// bprop min gradient:
long idx = indices[o]-1;
input[i+idx] = output[o];

  }
}