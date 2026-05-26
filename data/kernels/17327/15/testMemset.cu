#include "includes.h"
__global__ void testMemset(float* array, float value, int N){
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = threadindex;
if(i < N){
array[i] = value;
}

  }
}