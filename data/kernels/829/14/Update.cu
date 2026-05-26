#include "includes.h"
__global__ void Update(float *WHAT , float *WITH , float AMOUNT) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int idx = threadIdx.x + blockIdx.x * blockDim.x; // which voxel
WHAT[idx] +=AMOUNT*WITH[idx];

  }
}