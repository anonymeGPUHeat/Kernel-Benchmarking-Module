#include "includes.h"
__global__ void copySimilarity(float* similarities, int active_slices, int slices, int* activeMask, int target, int source)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = threadIdx.x + blockIdx.x * blockDim.x;
if (i >= active_slices)
return;
int slice = activeMask[i];
similarities[target*slices + slice] = similarities[source*slices + slice];

  }
}