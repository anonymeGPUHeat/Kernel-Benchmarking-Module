#include "includes.h"

#define BLOCK_SIZE 100
#define GRID_SIZE 100
#define N GRID_SIZE * BLOCK_SIZE


__global__ void VectorAdd (int *A, int *B, int *C) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int x = threadIdx.x + blockIdx.x * blockDim.x;
C[x] = A[x] + B[x];

  }
}