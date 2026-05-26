#include "includes.h"

#define N 24


__global__ void muestraIndice(float *a, float *b, float *c){
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {


int global = blockIdx.x * blockDim.x + threadIdx.x;

if(global < N){
a[global] = threadIdx.x;
b[global] = blockIdx.x;
c[global] = global;
}


  }
}