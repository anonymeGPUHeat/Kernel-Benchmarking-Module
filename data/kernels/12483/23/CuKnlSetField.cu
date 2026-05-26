#include "includes.h"
__global__ void CuKnlSetField( double xCells, double yCells, double* energy0, double* energy1)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

const int gid = threadIdx.x+blockIdx.x*blockDim.x;
energy1[gid] = energy0[gid];

  }
}