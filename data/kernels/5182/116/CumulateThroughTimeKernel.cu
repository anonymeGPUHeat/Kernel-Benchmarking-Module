#include "includes.h"
__global__ void CumulateThroughTimeKernel(float* memoryBlocks, int count, int sequenceLength)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int memoryIdx = blockDim.x * blockIdx.y * gridDim.x
+ blockDim.x * blockIdx.x
+ threadIdx.x;

if (memoryIdx < count)
{
for (size_t i = 1; i < sequenceLength; i++)
{
int memoryBlockOffset = i * count;
memoryBlocks[memoryIdx] += memoryBlocks[memoryBlockOffset + memoryIdx];
}
}

  }
}