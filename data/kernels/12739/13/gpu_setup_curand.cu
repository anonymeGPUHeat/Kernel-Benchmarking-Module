#include "includes.h"
__global__ void gpu_setup_curand(uint64_t seed, curandState *curand_states, uint32_t num_engines) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

uint64_t id =
blockIdx.y * gridDim.x * blockDim.x +
blockIdx.x * blockDim.x +
threadIdx.x;

while(id < num_engines)
{
curand_init(id + seed, 0, 0, &curand_states[id]);
id += blockDim.x * gridDim.x + blockDim.y * blockDim.y;
}

  }
}