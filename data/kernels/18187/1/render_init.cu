#include "includes.h"
// libs



__global__ void render_init(int mx, int my, curandState *randState, int seed) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

if (threadIdx.x == 0 && threadIdx.y == 0) {
curand_init(seed, 0, 0, randState);
}
int i = threadIdx.x + blockIdx.x * blockDim.x;
int j = threadIdx.y + blockIdx.y * blockDim.y;

if ((i >= mx) || (j >= my)) {
return;
}
int pixel_index = j * mx + i;
// same seed, different index
curand_init(seed + pixel_index, pixel_index, 0,
&randState[pixel_index]);

  }
}