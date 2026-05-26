#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "copy_kernel_frombuf.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
char *dest = NULL;
cudaMalloc(&dest, XSIZE*YSIZE*sizeof(char));
char *src = NULL;
cudaMalloc(&src, XSIZE*YSIZE*sizeof(char));
int rx_s = 1;
int rx_e = 1;
int ry_s = 1;
int ry_e = 1;
int rz_s = 1;
int rz_e = 1;
int x_step = 1;
int y_step = 1;
int z_step = 1;
int size_x = XSIZE*YSIZE;
int size_y = XSIZE*YSIZE;
int size_z = XSIZE*YSIZE;
int buf_strides_x = 2;
int buf_strides_y = 2;
int buf_strides_z = 2;
int type_size = XSIZE*YSIZE;
int dim = 2;
int OPS_soa = 1;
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
copy_kernel_frombuf<<<gridBlock,threadBlock>>>(dest,src,rx_s,rx_e,ry_s,ry_e,rz_s,rz_e,x_step,y_step,z_step,size_x,size_y,size_z,buf_strides_x,buf_strides_y,buf_strides_z,type_size,dim,OPS_soa);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
copy_kernel_frombuf<<<gridBlock,threadBlock>>>(dest,src,rx_s,rx_e,ry_s,ry_e,rz_s,rz_e,x_step,y_step,z_step,size_x,size_y,size_z,buf_strides_x,buf_strides_y,buf_strides_z,type_size,dim,OPS_soa);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
copy_kernel_frombuf<<<gridBlock,threadBlock>>>(dest,src,rx_s,rx_e,ry_s,ry_e,rz_s,rz_e,x_step,y_step,z_step,size_x,size_y,size_z,buf_strides_x,buf_strides_y,buf_strides_z,type_size,dim,OPS_soa);
cudaDeviceSynchronize();
}
cudaFree(dest);
cudaFree(src);
}