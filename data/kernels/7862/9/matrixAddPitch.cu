#include "includes.h"
__global__ void matrixAddPitch (int *a, int *b, int*c, int pitch) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {


int idx = threadIdx.x + blockIdx.x * blockDim.x;
int idy = threadIdx.y + blockIdx.y * blockDim.y;
if (idx > pitch || idy > HEIGHT) return;

c[idy * pitch + idx] = a[idy * pitch + idx] + b[idy * pitch + idx];

  }
}