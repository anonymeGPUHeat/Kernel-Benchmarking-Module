#include "includes.h"
__global__ void UpdateScalars(float *WHAT , float *WITH , float AMOUNT , float *MASS) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int idx = threadIdx.x + blockIdx.x * blockDim.x; // this defines the element
WHAT[idx] += AMOUNT*WITH[idx]/MASS[idx];

  }
}