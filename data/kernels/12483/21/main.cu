#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "set_chunk_data.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int x = 1;
int y = 1;
double dx = 1;
double dy = 1;
double *cell_x = NULL;
cudaMalloc(&cell_x, XSIZE*YSIZE*sizeof(double));
double *cell_y = NULL;
cudaMalloc(&cell_y, XSIZE*YSIZE*sizeof(double));
double *cell_dx = NULL;
cudaMalloc(&cell_dx, XSIZE*YSIZE*sizeof(double));
double *cell_dy = NULL;
cudaMalloc(&cell_dy, XSIZE*YSIZE*sizeof(double));
double *vertex_x = NULL;
cudaMalloc(&vertex_x, XSIZE*YSIZE*sizeof(double));
double *vertex_y = NULL;
cudaMalloc(&vertex_y, XSIZE*YSIZE*sizeof(double));
double *volume = NULL;
cudaMalloc(&volume, XSIZE*YSIZE*sizeof(double));
double *x_area = NULL;
cudaMalloc(&x_area, XSIZE*YSIZE*sizeof(double));
double *y_area = NULL;
cudaMalloc(&y_area, XSIZE*YSIZE*sizeof(double));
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
set_chunk_data<<<gridBlock,threadBlock>>>(x,y,dx,dy,cell_x,cell_y,cell_dx,cell_dy,vertex_x,vertex_y,volume,x_area,y_area);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
set_chunk_data<<<gridBlock,threadBlock>>>(x,y,dx,dy,cell_x,cell_y,cell_dx,cell_dy,vertex_x,vertex_y,volume,x_area,y_area);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
set_chunk_data<<<gridBlock,threadBlock>>>(x,y,dx,dy,cell_x,cell_y,cell_dx,cell_dy,vertex_x,vertex_y,volume,x_area,y_area);
cudaDeviceSynchronize();
}
cudaFree(cell_x);
cudaFree(cell_y);
cudaFree(cell_dx);
cudaFree(cell_dy);
cudaFree(vertex_x);
cudaFree(vertex_y);
cudaFree(volume);
cudaFree(x_area);
cudaFree(y_area);
}