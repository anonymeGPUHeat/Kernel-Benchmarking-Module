#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "init_vertex_group.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *row_group = NULL;
cudaMalloc(&row_group, XSIZE*YSIZE*sizeof(int));
bool *dl_matrix = NULL;
cudaMalloc(&dl_matrix, XSIZE*YSIZE*sizeof(bool));
int *vertex_num = NULL;
cudaMalloc(&vertex_num, XSIZE*YSIZE*sizeof(int));
int *t_cn = NULL;
cudaMalloc(&t_cn, XSIZE*YSIZE*sizeof(int));
int *t_rn = NULL;
cudaMalloc(&t_rn, XSIZE*YSIZE*sizeof(int));
int *offset_row = NULL;
cudaMalloc(&offset_row, XSIZE*YSIZE*sizeof(int));
int *offset_matrix = NULL;
cudaMalloc(&offset_matrix, XSIZE*YSIZE*sizeof(int));
int graph_count = 1;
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
init_vertex_group<<<gridBlock,threadBlock>>>(row_group,dl_matrix,vertex_num,t_cn,t_rn,offset_row,offset_matrix,graph_count);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
init_vertex_group<<<gridBlock,threadBlock>>>(row_group,dl_matrix,vertex_num,t_cn,t_rn,offset_row,offset_matrix,graph_count);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
init_vertex_group<<<gridBlock,threadBlock>>>(row_group,dl_matrix,vertex_num,t_cn,t_rn,offset_row,offset_matrix,graph_count);
cudaDeviceSynchronize();
}
cudaFree(row_group);
cudaFree(dl_matrix);
cudaFree(vertex_num);
cudaFree(t_cn);
cudaFree(t_rn);
cudaFree(offset_row);
cudaFree(offset_matrix);
}