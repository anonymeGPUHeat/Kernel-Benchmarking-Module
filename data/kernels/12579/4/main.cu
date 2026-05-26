#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "accel_3_body.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int n = XSIZE*YSIZE;
double *x = NULL;
cudaMalloc(&x, XSIZE*YSIZE*sizeof(double));
double *y = NULL;
cudaMalloc(&y, XSIZE*YSIZE*sizeof(double));
double *z = NULL;
cudaMalloc(&z, XSIZE*YSIZE*sizeof(double));
double *vx = NULL;
cudaMalloc(&vx, XSIZE*YSIZE*sizeof(double));
double *vy = NULL;
cudaMalloc(&vy, XSIZE*YSIZE*sizeof(double));
double *vz = NULL;
cudaMalloc(&vz, XSIZE*YSIZE*sizeof(double));
double *mass = NULL;
cudaMalloc(&mass, XSIZE*YSIZE*sizeof(double));
double dt = 1;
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
accel_3_body<<<gridBlock,threadBlock>>>(n,x,y,z,vx,vy,vz,mass,dt);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
accel_3_body<<<gridBlock,threadBlock>>>(n,x,y,z,vx,vy,vz,mass,dt);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
accel_3_body<<<gridBlock,threadBlock>>>(n,x,y,z,vx,vy,vz,mass,dt);
cudaDeviceSynchronize();
}
cudaFree(x);
cudaFree(y);
cudaFree(z);
cudaFree(vx);
cudaFree(vy);
cudaFree(vz);
cudaFree(mass);
}