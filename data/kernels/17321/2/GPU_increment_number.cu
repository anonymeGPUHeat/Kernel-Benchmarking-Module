#include "includes.h"
__global__ void GPU_increment_number(int* buffer, int initial)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

buffer[0] = 1 + initial;

  }
}