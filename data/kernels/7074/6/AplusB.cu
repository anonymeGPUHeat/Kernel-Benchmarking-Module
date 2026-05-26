#include "includes.h"
__global__ void AplusB(int *ret, int a, int b) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

ret[threadIdx.x] = a + b + threadIdx.x;

  }
}