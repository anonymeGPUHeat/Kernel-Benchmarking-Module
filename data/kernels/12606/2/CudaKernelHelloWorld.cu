#include "includes.h"
__global__ void CudaKernelHelloWorld(char *a, int *b)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

a[threadIdx.x] += b[threadIdx.x];

  }
}