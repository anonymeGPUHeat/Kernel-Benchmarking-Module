#include "includes.h"


__global__ void AddIntsCUDA(int *a, int *b) //Kernel Definition
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

*a = *a + *b;

  }
}