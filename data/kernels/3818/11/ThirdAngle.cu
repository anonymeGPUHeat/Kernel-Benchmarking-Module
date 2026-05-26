#include "includes.h"
__global__ void ThirdAngle(int *a1, int *a2, int *a3)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

*a3 = (180-*a1-*a2);

  }
}