#include "includes.h"
__global__ void matByConst(unsigned char *img, unsigned char *result, int alpha, int cols, int rows) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int row = blockIdx.y * blockDim.y + threadIdx.y;
int col = blockIdx.x * blockDim.x + threadIdx.x;
if (row < rows && col < cols) {
int idx = row * cols + col;
result[idx] = img[idx] * alpha;
}

  }
}