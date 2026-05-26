#include "includes.h"
__global__ void copyFromOpenMM( float *target, float *source, int N ) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

const int elementNum = blockIdx.x * blockDim.x + threadIdx.x;
if( elementNum > N ) {
return;
}

const int atom = elementNum / 3;
target[elementNum] = source[4 * atom + elementNum % 3];

  }
}