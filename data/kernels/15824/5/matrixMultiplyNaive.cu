#include "includes.h"
__global__ void matrixMultiplyNaive(float * A, float * B, float * C, int N,int K,int M)
{
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {


int Row = blockDim.y*blockIdx.y + threadIdx.y; //To generate ids of threads.
int Col = blockDim.x*blockIdx.x + threadIdx.x;

if(Row<N && Col<M)
{
float Cvalue = 0.0;
int k;
for(k=0;k<K;k++)
{
Cvalue += A[Row*K+k] * B[k*M+Col];
}
C[Row*M+Col] = Cvalue;
}

  }
}