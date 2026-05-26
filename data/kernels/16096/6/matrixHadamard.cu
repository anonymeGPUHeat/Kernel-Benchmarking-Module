#include "includes.h"
__global__ void matrixHadamard(double *a, double *b, double *c, int cr, int cc){
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {


long x = blockIdx.x * blockDim.x + threadIdx.x; // col
long y = blockIdx.y * blockDim.y + threadIdx.y; // row

if(x < cc && y < cr){
c[y * cc + x] = a[y * cc + x] * b[y * cc + x];
}


  }
}