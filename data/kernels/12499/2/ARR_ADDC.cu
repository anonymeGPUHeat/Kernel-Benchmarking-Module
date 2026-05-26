#include "includes.h"
__global__ void ARR_ADDC(float* result, float* in1, float* in2, int N)
{
int index = blockDim.x * blockIdx.x + threadIdx.x;
if (index < N)
{
for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20)
{
result[index] = in1[index] + in2[index];
}
}
}