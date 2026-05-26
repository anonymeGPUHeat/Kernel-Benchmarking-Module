#include "includes.h"
__global__ void GeometricBrownianMotion( float *d_a, float mu, float sigma, float dt, curandState_t *states, unsigned int size)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

int i = threadIdx.x + blockDim.x * blockIdx.x;
if (i < size)
{
d_a[i] += d_a[i] * ( (dt*mu) + (sigma*sqrt(dt)*curand_normal(&states[i])));
}

  }
}