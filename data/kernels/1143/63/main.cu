#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "aux_fields.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double *V = NULL;
cudaMalloc(&V, XSIZE*YSIZE*sizeof(double));
double *K = NULL;
cudaMalloc(&K, XSIZE*YSIZE*sizeof(double));
double gdt = 1;
double dt = 1;
double *Ax = NULL;
cudaMalloc(&Ax, XSIZE*YSIZE*sizeof(double));
double *Ay = NULL;
cudaMalloc(&Ay, XSIZE*YSIZE*sizeof(double));
double *Az = NULL;
cudaMalloc(&Az, XSIZE*YSIZE*sizeof(double));
double *px = NULL;
cudaMalloc(&px, XSIZE*YSIZE*sizeof(double));
double *py = NULL;
cudaMalloc(&py, XSIZE*YSIZE*sizeof(double));
double *pz = NULL;
cudaMalloc(&pz, XSIZE*YSIZE*sizeof(double));
double *pAx = NULL;
cudaMalloc(&pAx, XSIZE*YSIZE*sizeof(double));
double *pAy = NULL;
cudaMalloc(&pAy, XSIZE*YSIZE*sizeof(double));
double *pAz = NULL;
cudaMalloc(&pAz, XSIZE*YSIZE*sizeof(double));
double2 *GV = NULL;
cudaMalloc(&GV, XSIZE*YSIZE*sizeof(double2));
double2 *EV = NULL;
cudaMalloc(&EV, XSIZE*YSIZE*sizeof(double2));
double2 *GK = NULL;
cudaMalloc(&GK, XSIZE*YSIZE*sizeof(double2));
double2 *EK = NULL;
cudaMalloc(&EK, XSIZE*YSIZE*sizeof(double2));
double2 *GpAx = NULL;
cudaMalloc(&GpAx, XSIZE*YSIZE*sizeof(double2));
double2 *GpAy = NULL;
cudaMalloc(&GpAy, XSIZE*YSIZE*sizeof(double2));
double2 *GpAz = NULL;
cudaMalloc(&GpAz, XSIZE*YSIZE*sizeof(double2));
double2 *EpAx = NULL;
cudaMalloc(&EpAx, XSIZE*YSIZE*sizeof(double2));
double2 *EpAy = NULL;
cudaMalloc(&EpAy, XSIZE*YSIZE*sizeof(double2));
double2 *EpAz = NULL;
cudaMalloc(&EpAz, XSIZE*YSIZE*sizeof(double2));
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
aux_fields<<<gridBlock,threadBlock>>>(V,K,gdt,dt,Ax,Ay,Az,px,py,pz,pAx,pAy,pAz,GV,EV,GK,EK,GpAx,GpAy,GpAz,EpAx,EpAy,EpAz);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
aux_fields<<<gridBlock,threadBlock>>>(V,K,gdt,dt,Ax,Ay,Az,px,py,pz,pAx,pAy,pAz,GV,EV,GK,EK,GpAx,GpAy,GpAz,EpAx,EpAy,EpAz);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
aux_fields<<<gridBlock,threadBlock>>>(V,K,gdt,dt,Ax,Ay,Az,px,py,pz,pAx,pAy,pAz,GV,EV,GK,EK,GpAx,GpAy,GpAz,EpAx,EpAy,EpAz);
cudaDeviceSynchronize();
}
cudaFree(V);
cudaFree(K);
cudaFree(Ax);
cudaFree(Ay);
cudaFree(Az);
cudaFree(px);
cudaFree(py);
cudaFree(pz);
cudaFree(pAx);
cudaFree(pAy);
cudaFree(pAz);
cudaFree(GV);
cudaFree(EV);
cudaFree(GK);
cudaFree(EK);
cudaFree(GpAx);
cudaFree(GpAy);
cudaFree(GpAz);
cudaFree(EpAx);
cudaFree(EpAy);
cudaFree(EpAz);
}