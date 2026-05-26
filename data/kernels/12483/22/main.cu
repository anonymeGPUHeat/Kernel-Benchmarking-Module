#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "field_summary.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
const int x_inner = 1;
const int y_inner = 1;
const int halo_depth = 1;
const double *volume = NULL;
cudaMalloc(&volume, XSIZE*YSIZE*sizeof(const double));
const double *density = NULL;
cudaMalloc(&density, XSIZE*YSIZE*sizeof(const double));
const double *energy0 = NULL;
cudaMalloc(&energy0, XSIZE*YSIZE*sizeof(const double));
const double *u = NULL;
cudaMalloc(&u, XSIZE*YSIZE*sizeof(const double));
double *vol_out = NULL;
cudaMalloc(&vol_out, XSIZE*YSIZE*sizeof(double));
double *mass_out = NULL;
cudaMalloc(&mass_out, XSIZE*YSIZE*sizeof(double));
double *ie_out = NULL;
cudaMalloc(&ie_out, XSIZE*YSIZE*sizeof(double));
double *temp_out = NULL;
cudaMalloc(&temp_out, XSIZE*YSIZE*sizeof(double));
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
field_summary<<<gridBlock,threadBlock>>>(x_inner,y_inner,halo_depth,volume,density,energy0,u,vol_out,mass_out,ie_out,temp_out);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
field_summary<<<gridBlock,threadBlock>>>(x_inner,y_inner,halo_depth,volume,density,energy0,u,vol_out,mass_out,ie_out,temp_out);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
field_summary<<<gridBlock,threadBlock>>>(x_inner,y_inner,halo_depth,volume,density,energy0,u,vol_out,mass_out,ie_out,temp_out);
cudaDeviceSynchronize();
}
cudaFree(volume);
cudaFree(density);
cudaFree(energy0);
cudaFree(u);
cudaFree(vol_out);
cudaFree(mass_out);
cudaFree(ie_out);
cudaFree(temp_out);
}