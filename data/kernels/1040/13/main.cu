#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "get_conflict_edge.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *dl_matrix = NULL;
cudaMalloc(&dl_matrix, XSIZE*YSIZE*sizeof(int));
int *deleted_rows = NULL;
cudaMalloc(&deleted_rows, XSIZE*YSIZE*sizeof(int));
int *deleted_cols = NULL;
cudaMalloc(&deleted_cols, XSIZE*YSIZE*sizeof(int));
int *row_group = NULL;
cudaMalloc(&row_group, XSIZE*YSIZE*sizeof(int));
const int conflict_node_id = 1;
const int search_depth = 1;
int *conflict_edge = NULL;
cudaMalloc(&conflict_edge, XSIZE*YSIZE*sizeof(int));
const int vertex_num = 1;
const int total_dl_matrix_row_num = 1;
const int total_dl_matrix_col_num = 1;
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
get_conflict_edge<<<gridBlock,threadBlock>>>(dl_matrix,deleted_rows,deleted_cols,row_group,conflict_node_id,search_depth,conflict_edge,vertex_num,total_dl_matrix_row_num,total_dl_matrix_col_num);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
get_conflict_edge<<<gridBlock,threadBlock>>>(dl_matrix,deleted_rows,deleted_cols,row_group,conflict_node_id,search_depth,conflict_edge,vertex_num,total_dl_matrix_row_num,total_dl_matrix_col_num);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
get_conflict_edge<<<gridBlock,threadBlock>>>(dl_matrix,deleted_rows,deleted_cols,row_group,conflict_node_id,search_depth,conflict_edge,vertex_num,total_dl_matrix_row_num,total_dl_matrix_col_num);
cudaDeviceSynchronize();
}
cudaFree(dl_matrix);
cudaFree(deleted_rows);
cudaFree(deleted_cols);
cudaFree(row_group);
cudaFree(conflict_edge);
}