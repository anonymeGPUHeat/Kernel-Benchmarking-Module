#include "includes.h"
__global__ void Matrix_getCol_FloatId_naive(const float * A , int Acount, int Acols, float * out0 , int out0count, int out0cols, float col_id)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int id = blockDim.x*blockIdx.y*gridDim.x	+ blockDim.x*blockIdx.x	+ threadIdx.x;
if (id<Acount/Acols)
{
out0[id] = A[id*Acols + (int)col_id];
}

  }
}