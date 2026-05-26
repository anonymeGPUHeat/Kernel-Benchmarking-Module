#include "includes.h"
#define NTHREADS 512





// Updates the column norms by subtracting the Hadamard-square of the
// Householder vector.
//
// N.B.:  Overflow incurred in computing the square should already have
// been detected in the original norm construction.

__global__ void UpdateHHNorms(int cols, float *dV, float *dNorms) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {

// Copyright 2009, Mark Seligman at Rapid Biologics, LLC.  All rights
// reserved.

int colIndex = threadIdx.x + blockIdx.x * blockDim.x;
if (colIndex < cols) {
float val = dV[colIndex];
dNorms[colIndex] -= val * val;
}

  }
}