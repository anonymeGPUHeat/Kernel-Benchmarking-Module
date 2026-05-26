#include "includes.h"
__global__ void _init_mat(float *m, float val, int len){
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int tid = blockIdx.x * blockDim.x + threadIdx.x;
if(tid < len){
m[tid] = val;
}

  }
}