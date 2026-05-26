#include "includes.h"
__global__ void Compute_Path(int *Md, const int Width, const int k)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

//2 Thread ID
int ROW = blockIdx.x;
int COL = threadIdx.x;


if (Md[ROW * Width + COL] > Md[ROW * Width + k] + Md[k * Width + COL])
Md[ROW * Width + COL] = Md[ROW * Width + k] + Md[k * Width + COL];

  }
}