#include "includes.h"
__global__ void Vector_Addition (  int *dev_a ,  int *dev_b , int *dev_c)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

//Lay ra id cua thread trong 1 block.
int tid = blockIdx.x ; // blockDim.x*blockIdx.x+threadIdx.x

if ( tid < N )
*(dev_c+tid) = *(dev_a+tid) + *(dev_b+tid) ;


  }
}