#include "includes.h"
__global__ void gpu_distance(int* data, float* distance, int* point, int n, int dim) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = blockIdx.x * blockDim.x + threadIdx.x;

if (i >= n)
return;

float d = 0;

for(int j = 0; j<dim; j++)
d += abs(data[i*dim + j] - point[j]);

distance[i] = d;

  }
}