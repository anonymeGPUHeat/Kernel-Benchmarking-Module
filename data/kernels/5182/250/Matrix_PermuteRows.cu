#include "includes.h"
__global__ void Matrix_PermuteRows(const float * A , int Acount, int Acols, const float * B , int Bcount, int Bcols, float * out0 , int out0count, int out0cols)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int id = blockDim.x*blockIdx.y*gridDim.x	+   blockDim.x*blockIdx.x	  +   threadIdx.x;
int id_row, id_col, id_rowNew;
if (id<Acount)
{
id_row = id/Acols;
id_col = id%Acols;
id_rowNew = B[id_row]*Acols;
out0[id] = A[id_col + id_rowNew];
}

  }
}