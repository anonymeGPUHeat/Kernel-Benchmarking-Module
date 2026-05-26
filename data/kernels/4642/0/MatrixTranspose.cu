#include "includes.h"








__global__ void MatrixTranspose(float *a,float *b,int nx, int ny){
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int ix = threadIdx.x+ blockIdx.x*blockDim.x;
int iy = threadIdx.y+ blockIdx.y*blockDim.y;
int idx = ix*ny + iy;
int odx= iy*nx + ix;

if((ix<nx)&&(iy<ny)){
b[odx]=a[idx];
}


  }
}