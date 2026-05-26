#include "includes.h"
__global__ void ReplaceNANs(float* buffer, float value, int size){
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int offset = CUDASTDOFFSET;
float current = buffer[offset];
current = isfinite(current) ? current : value;
if(offset < size ) buffer[offset] = current;

  }
}