#include "includes.h"

// ERROR CHECKING MACROS //////////////////////////////////////////////////////

__global__ void matrixElementWiseMultiplicationKernelNaive(const float* A, const float* B, float* C, int a, int b) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {


int ROW = blockIdx.y*blockDim.y+threadIdx.y;
int COL = blockIdx.x*blockDim.x+threadIdx.x;

if (ROW < a && COL < b) {
C[ROW * a + COL] = A[ROW * b + COL]*B[ROW * b + COL];
}

  }
}