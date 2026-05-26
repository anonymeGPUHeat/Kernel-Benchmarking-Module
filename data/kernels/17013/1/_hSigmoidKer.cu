#include "includes.h"
__global__ void _hSigmoidKer(float const *in, float *out, int size) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int index = threadIdx.x + blockIdx.x * blockDim.x;
if (index >= size)
return ;

if (in[index] > 3 )
out[index] = 1;
else if (in[index] < -3)
out[index] = 0;
else
out[index] = (in[index] + 3)/6;

  }
}