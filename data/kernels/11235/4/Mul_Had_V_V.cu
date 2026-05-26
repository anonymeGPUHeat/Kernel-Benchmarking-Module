#include "includes.h"






















__device__ curandState randomStates[256];



__global__ void Mul_Had_V_V(const float* a, const float* b, float* out, const int n)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int blockId = blockIdx.y * gridDim.x + blockIdx.x;
int i = blockId * blockDim.x + threadIdx.x;

if (i < n)
{
out[i] = a[i] * b[i];
}

  }
}