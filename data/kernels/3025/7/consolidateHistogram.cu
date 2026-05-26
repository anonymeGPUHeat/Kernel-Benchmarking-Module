#include "includes.h"
__global__ void consolidateHistogram(ulong*blockHistograms,ulong* cudaHistogram,uint numBlocks) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int tid = threadIdx.x;

for (uint j=0;j<numBlocks;j++) {
cudaHistogram[tid]+=blockHistograms[j*256+tid];
}

  }
}