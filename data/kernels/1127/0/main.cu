#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "update_mean.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double *pressure_mean_d = NULL;
cudaMalloc(&pressure_mean_d, XSIZE*YSIZE*sizeof(double));
double *pressure_d = NULL;
cudaMalloc(&pressure_d, XSIZE*YSIZE*sizeof(double));
double *Rho_mean_d = NULL;
cudaMalloc(&Rho_mean_d, XSIZE*YSIZE*sizeof(double));
double *Rho_d = NULL;
cudaMalloc(&Rho_d, XSIZE*YSIZE*sizeof(double));
double *Mh_mean_d = NULL;
cudaMalloc(&Mh_mean_d, XSIZE*YSIZE*sizeof(double));
double *Mh_d = NULL;
cudaMalloc(&Mh_d, XSIZE*YSIZE*sizeof(double));
double *Wh_mean_d = NULL;
cudaMalloc(&Wh_mean_d, XSIZE*YSIZE*sizeof(double));
double *Wh_d = NULL;
cudaMalloc(&Wh_d, XSIZE*YSIZE*sizeof(double));
int n_since_out = 1;
int num = 1;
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
update_mean<<<gridBlock,threadBlock>>>(pressure_mean_d,pressure_d,Rho_mean_d,Rho_d,Mh_mean_d,Mh_d,Wh_mean_d,Wh_d,n_since_out,num);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
update_mean<<<gridBlock,threadBlock>>>(pressure_mean_d,pressure_d,Rho_mean_d,Rho_d,Mh_mean_d,Mh_d,Wh_mean_d,Wh_d,n_since_out,num);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
update_mean<<<gridBlock,threadBlock>>>(pressure_mean_d,pressure_d,Rho_mean_d,Rho_d,Mh_mean_d,Mh_d,Wh_mean_d,Wh_d,n_since_out,num);
cudaDeviceSynchronize();
}
cudaFree(pressure_mean_d);
cudaFree(pressure_d);
cudaFree(Rho_mean_d);
cudaFree(Rho_d);
cudaFree(Mh_mean_d);
cudaFree(Mh_d);
cudaFree(Wh_mean_d);
cudaFree(Wh_d);
}