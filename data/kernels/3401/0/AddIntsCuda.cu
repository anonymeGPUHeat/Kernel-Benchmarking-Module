#include "includes.h"

using namespace std;




__global__ void AddIntsCuda(int *a, int *b)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = threadIdx.x;
a[i] += b[i];

  }
}