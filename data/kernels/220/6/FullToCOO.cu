#include "includes.h"
__global__ void FullToCOO(int numElem, float* H_vals, double* hamilValues, int dim)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {


int i = threadIdx.x + blockDim.x*blockIdx.x;

if (i < numElem)
{

hamilValues[i] = H_vals[i];


}

  }
}