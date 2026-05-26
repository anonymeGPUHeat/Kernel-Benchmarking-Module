#include "includes.h"
__global__ void minusTanh(float* out, float* in1, float* in2, int size){
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int id = blockIdx.x * blockDim.x + threadIdx.x;

if(id < size)
out[id] = in1[id] - in2[id];

  }
}