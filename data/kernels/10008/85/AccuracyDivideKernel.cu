#include "includes.h"
__global__ void AccuracyDivideKernel(const int N, float* accuracy) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

*accuracy /= N;

  }
}