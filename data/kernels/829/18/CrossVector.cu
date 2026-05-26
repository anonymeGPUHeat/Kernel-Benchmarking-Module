#include "includes.h"
__global__ void CrossVector(float *first , float *second) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {


int idx = threadIdx.x + blockIdx.x * blockDim.x; // the element of the vector
first[idx] *= sqrtf(second[idx]);


  }
}