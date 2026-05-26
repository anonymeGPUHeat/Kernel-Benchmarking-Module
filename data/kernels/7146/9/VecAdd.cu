#include "includes.h"
__global__ void VecAdd(const int* A, const int* B, int* C, int N) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {


// Index holen
int i = blockDim.x * blockIdx.x + threadIdx.x;

if (i < N)
C[i] = A[i] + B[i];


  }
}