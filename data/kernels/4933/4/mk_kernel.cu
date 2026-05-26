#include "includes.h"
__global__ void mk_kernel(char* keep_mem, size_t bytes)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

for (unsigned i=0; i<bytes; ++i)
{
keep_mem[i] = 0;
}

  }
}