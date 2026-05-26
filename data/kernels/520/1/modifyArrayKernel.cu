#include "includes.h"
__global__ void modifyArrayKernel(int *val, int *arr){
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = blockDim.x * blockIdx.x + threadIdx.x;
if (i < 6 && arr[i] > -1)
arr[i] = arr[i] - *val;

  }
}