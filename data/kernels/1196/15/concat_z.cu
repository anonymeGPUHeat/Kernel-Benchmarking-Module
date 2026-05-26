#include "includes.h"
__global__ void concat_z(size_t sz, float_t* src, float_t* dest, float_t* z, size_t stride)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

size_t index = blockDim.x * blockIdx.x + threadIdx.x;

if(index < sz)
{
if(index>=stride)
{
dest[index]=src[index-stride];
}
else
{
dest[index]=z[index];
}
}

  }
}