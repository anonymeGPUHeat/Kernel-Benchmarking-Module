#include "includes.h"
__global__ void matrixAdd_A_Kernel(float* A, float* B, float* C, size_t pitch, int width){
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {


//compute indexes
int row = blockIdx.x * blockDim.x + threadIdx.x;
int col = blockIdx.y * blockDim.y + threadIdx.y;

int rowWidthWithPad = pitch/sizeof(float);


if(row < width && col < width)
C[row * rowWidthWithPad  + col] = A[row * rowWidthWithPad  + col] + B[row * rowWidthWithPad  + col];


  }
}