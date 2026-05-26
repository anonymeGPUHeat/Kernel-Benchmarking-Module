#include "includes.h"
__global__ void VecAdd(double* A,double* B,double* C)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

// extern __shared__ float sdata[];
int i=threadIdx.x;
C[i]=A[i]+B[i];


  }
}