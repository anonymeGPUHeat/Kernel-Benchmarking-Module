#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "kContract.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
float *expanded_data = NULL;
cudaMalloc(&expanded_data, XSIZE*YSIZE*sizeof(float));
float *targets = NULL;
cudaMalloc(&targets, XSIZE*YSIZE*sizeof(float));
int num_images = 1;
int num_input_channels = 1;
int image_size_y = XSIZE*YSIZE;
int image_size_x = XSIZE*YSIZE;
int num_modules_y = 1;
int num_modules_x = 1;
int kernel_size_y = XSIZE*YSIZE;
int kernel_size_x = XSIZE*YSIZE;
int padding_y = 1;
int padding_x = 1;
int stride_y = 2;
int stride_x = 2;
int num_modules_batch = 2;
int module_id_offset = 1;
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
kContract<<<gridBlock,threadBlock>>>(expanded_data,targets,num_images,num_input_channels,image_size_y,image_size_x,num_modules_y,num_modules_x,kernel_size_y,kernel_size_x,padding_y,padding_x,stride_y,stride_x,num_modules_batch,module_id_offset);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
kContract<<<gridBlock,threadBlock>>>(expanded_data,targets,num_images,num_input_channels,image_size_y,image_size_x,num_modules_y,num_modules_x,kernel_size_y,kernel_size_x,padding_y,padding_x,stride_y,stride_x,num_modules_batch,module_id_offset);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
kContract<<<gridBlock,threadBlock>>>(expanded_data,targets,num_images,num_input_channels,image_size_y,image_size_x,num_modules_y,num_modules_x,kernel_size_y,kernel_size_x,padding_y,padding_x,stride_y,stride_x,num_modules_batch,module_id_offset);
cudaDeviceSynchronize();
}
cudaFree(expanded_data);
cudaFree(targets);
}