#include "includes.h"
using namespace std;


__global__ void AddIntsCUDA(int *a, int *b)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

a[0] += b[0];

  }
}