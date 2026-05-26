#include "includes.h"
__global__ void minusKernel(float* A, int size){
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int id = blockIdx.x * blockDim.x + threadIdx.x;

if(id < size){
A[id] = 1 - A[id];
}

  }
}