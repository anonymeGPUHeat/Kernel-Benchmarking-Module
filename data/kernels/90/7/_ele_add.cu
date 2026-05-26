#include "includes.h"
__global__ void _ele_add(float *m, float *target, float val, int len){
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int tid = blockIdx.x * blockDim.x + threadIdx.x;
if(tid < len){
target[tid] = val + m[tid];
}

  }
}