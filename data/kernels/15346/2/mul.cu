#include "includes.h"
__global__ void mul(int *a, int *b, int *c)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

*c = *a * *b;

  }
}