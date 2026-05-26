#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "block_QR.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *z = NULL;
cudaMalloc(&z, XSIZE*YSIZE*sizeof(float));
float *z1 = NULL;
cudaMalloc(&z1, XSIZE*YSIZE*sizeof(float));
float *vector = NULL;
cudaMalloc(&vector, XSIZE*YSIZE*sizeof(float));
float *vector1 = NULL;
cudaMalloc(&vector1, XSIZE*YSIZE*sizeof(float));
float *Q = NULL;
cudaMalloc(&Q, XSIZE*YSIZE*sizeof(float));
float *NewQ = NULL;
cudaMalloc(&NewQ, XSIZE*YSIZE*sizeof(float));
float *R = NULL;
cudaMalloc(&R, XSIZE*YSIZE*sizeof(float));
float *PrevM = NULL;
cudaMalloc(&PrevM, XSIZE*YSIZE*sizeof(float));
float *NewM = NULL;
cudaMalloc(&NewM, XSIZE*YSIZE*sizeof(float));
int *converged = NULL;
cudaMalloc(&converged, XSIZE*YSIZE*sizeof(int));
float *eigenvector = NULL;
cudaMalloc(&eigenvector, XSIZE*YSIZE*sizeof(float));
const int *WidthOfMatrix = NULL;
cudaMalloc(&WidthOfMatrix, XSIZE*YSIZE*sizeof(const int));
const int *ind = NULL;
cudaMalloc(&ind, XSIZE*YSIZE*sizeof(const int));
const int *vind = NULL;
cudaMalloc(&vind, XSIZE*YSIZE*sizeof(const int));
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
block_QR<<<gridBlock,threadBlock>>>(z,z1,vector,vector1,Q,NewQ,R,PrevM,NewM,converged,eigenvector,WidthOfMatrix,ind,vind);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
block_QR<<<gridBlock,threadBlock>>>(z,z1,vector,vector1,Q,NewQ,R,PrevM,NewM,converged,eigenvector,WidthOfMatrix,ind,vind);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
block_QR<<<gridBlock,threadBlock>>>(z,z1,vector,vector1,Q,NewQ,R,PrevM,NewM,converged,eigenvector,WidthOfMatrix,ind,vind);
cudaDeviceSynchronize();
}
cudaFree(z);
cudaFree(z1);
cudaFree(vector);
cudaFree(vector1);
cudaFree(Q);
cudaFree(NewQ);
cudaFree(R);
cudaFree(PrevM);
cudaFree(NewM);
cudaFree(converged);
cudaFree(eigenvector);
cudaFree(WidthOfMatrix);
cudaFree(ind);
cudaFree(vind);
}