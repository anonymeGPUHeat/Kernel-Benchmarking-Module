#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "fill_bspline_4.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const float4 *xyzq = NULL;
cudaMalloc(&xyzq, XSIZE*YSIZE*sizeof(const float4));
const int ncoord = 1;
const float *recip = NULL;
cudaMalloc(&recip, XSIZE*YSIZE*sizeof(const float));
const int nfftx = 1;
const int nffty = 1;
const int nfftz = 1;
int *gix = NULL;
cudaMalloc(&gix, XSIZE*YSIZE*sizeof(int));
int *giy = NULL;
cudaMalloc(&giy, XSIZE*YSIZE*sizeof(int));
int *giz = NULL;
cudaMalloc(&giz, XSIZE*YSIZE*sizeof(int));
float *charge = NULL;
cudaMalloc(&charge, XSIZE*YSIZE*sizeof(float));
float *thetax = NULL;
cudaMalloc(&thetax, XSIZE*YSIZE*sizeof(float));
float *thetay = NULL;
cudaMalloc(&thetay, XSIZE*YSIZE*sizeof(float));
float *thetaz = NULL;
cudaMalloc(&thetaz, XSIZE*YSIZE*sizeof(float));
float *dthetax = NULL;
cudaMalloc(&dthetax, XSIZE*YSIZE*sizeof(float));
float *dthetay = NULL;
cudaMalloc(&dthetay, XSIZE*YSIZE*sizeof(float));
float *dthetaz = NULL;
cudaMalloc(&dthetaz, XSIZE*YSIZE*sizeof(float));
int iXSIZE= XSIZE;
int iYSIZE= YSIZE;
while(iXSIZE%BLOCKX!=0)
{
iXSIZE++;
}
while(iYSIZE%BLOCKY!=0)
{
iYSIZE++;
}
dim3 gridBlock(iXSIZE/BLOCKX, iYSIZE/BLOCKY);
dim3 threadBlock(BLOCKX, BLOCKY);
cudaFree(0);
fill_bspline_4<<<gridBlock,threadBlock>>>(xyzq,ncoord,recip,nfftx,nffty,nfftz,gix,giy,giz,charge,thetax,thetay,thetaz,dthetax,dthetay,dthetaz);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
fill_bspline_4<<<gridBlock,threadBlock>>>(xyzq,ncoord,recip,nfftx,nffty,nfftz,gix,giy,giz,charge,thetax,thetay,thetaz,dthetax,dthetay,dthetaz);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
fill_bspline_4<<<gridBlock,threadBlock>>>(xyzq,ncoord,recip,nfftx,nffty,nfftz,gix,giy,giz,charge,thetax,thetay,thetaz,dthetax,dthetay,dthetaz);
cudaDeviceSynchronize();
}
cudaFree(xyzq);
cudaFree(recip);
cudaFree(gix);
cudaFree(giy);
cudaFree(giz);
cudaFree(charge);
cudaFree(thetax);
cudaFree(thetay);
cudaFree(thetaz);
cudaFree(dthetax);
cudaFree(dthetay);
cudaFree(dthetaz);
}