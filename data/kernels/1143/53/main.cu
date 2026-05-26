#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kring_rotation_Ax.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double *x = NULL;
cudaMalloc(&x, XSIZE*YSIZE*sizeof(double));
double *y = NULL;
cudaMalloc(&y, XSIZE*YSIZE*sizeof(double));
double *z = NULL;
cudaMalloc(&z, XSIZE*YSIZE*sizeof(double));
double xMax = 1;
double yMax = 1;
double zMax = 1;
double omegaX = 1;
double omegaY = 1;
double omegaZ = 1;
double omega = 1;
double fudge = 1;
double *A = NULL;
cudaMalloc(&A, XSIZE*YSIZE*sizeof(double));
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
kring_rotation_Ax<<<gridBlock,threadBlock>>>(x,y,z,xMax,yMax,zMax,omegaX,omegaY,omegaZ,omega,fudge,A);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kring_rotation_Ax<<<gridBlock,threadBlock>>>(x,y,z,xMax,yMax,zMax,omegaX,omegaY,omegaZ,omega,fudge,A);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kring_rotation_Ax<<<gridBlock,threadBlock>>>(x,y,z,xMax,yMax,zMax,omegaX,omegaY,omegaZ,omega,fudge,A);
cudaDeviceSynchronize();
}
cudaFree(x);
cudaFree(y);
cudaFree(z);
cudaFree(A);
}