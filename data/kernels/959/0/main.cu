#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "inverse_dft_with_w_correction.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
double2 *grid = NULL;
cudaMalloc(&grid, XSIZE*YSIZE*sizeof(double2));
size_t grid_pitch = 2;
const double3 *visibilities = NULL;
cudaMalloc(&visibilities, XSIZE*YSIZE*sizeof(const double3));
const double2 *vis_intensity = NULL;
cudaMalloc(&vis_intensity, XSIZE*YSIZE*sizeof(const double2));
int vis_count = 1;
int batch_count = 2;
int x_offset = 1;
int y_offset = 1;
int render_size = XSIZE*YSIZE;
double cell_size = XSIZE*YSIZE;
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
inverse_dft_with_w_correction<<<gridBlock,threadBlock>>>(grid,grid_pitch,visibilities,vis_intensity,vis_count,batch_count,x_offset,y_offset,render_size,cell_size);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
inverse_dft_with_w_correction<<<gridBlock,threadBlock>>>(grid,grid_pitch,visibilities,vis_intensity,vis_count,batch_count,x_offset,y_offset,render_size,cell_size);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
inverse_dft_with_w_correction<<<gridBlock,threadBlock>>>(grid,grid_pitch,visibilities,vis_intensity,vis_count,batch_count,x_offset,y_offset,render_size,cell_size);
cudaDeviceSynchronize();
}
cudaFree(grid);
cudaFree(visibilities);
cudaFree(vis_intensity);
}