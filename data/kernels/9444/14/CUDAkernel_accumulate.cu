#include "includes.h"
__global__ void CUDAkernel_accumulate( float* buffer, int addSize, int size )
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int index = CUDASTDOFFSET;
float a = buffer[index];
float b = buffer[index+addSize];
if( index+addSize < size )
{
buffer[index] = a+b;
}

  }
}