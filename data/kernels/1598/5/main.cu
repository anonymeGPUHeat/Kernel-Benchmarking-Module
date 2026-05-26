#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <curand_kernel.h>
#include <stdlib.h>
#include <cuda.h>
#include "update_cluster.cu"
#include<iostream>
using namespace std;
int matrices_[7][2] = {{240,240},{496,496},{784,784},{1016,1016},{1232,1232},{1680,1680},{2024,2024}};
int blocks_[13][2] = {{1,1024}, {2,512}, {4,256}, {8,128}, {16,64},{32,32}, {64,16}, {128,8}, {256,4}, {512,2},{1024,1}, {4,128}, {8,64}};
int main(int argc, char **argv) {
cudaSetDevice(0);
char* p;int matrix_idx=strtol(argv[1], &p, 10);
int block_idx=strtol(argv[2], &p, 10);
int XSIZE=matrices_[matrix_idx][0],YSIZE=matrices_[matrix_idx][1],BLOCKX=blocks_[block_idx][0],BLOCKY=blocks_[block_idx][1];
int *cluster = NULL;
cudaMalloc(&cluster, XSIZE*YSIZE*sizeof(int));
float *centroid = NULL;
cudaMalloc(&centroid, XSIZE*YSIZE*sizeof(float));
float *B_c = NULL;
cudaMalloc(&B_c, XSIZE*YSIZE*sizeof(float));
float *G_c = NULL;
cudaMalloc(&G_c, XSIZE*YSIZE*sizeof(float));
float *R_c = NULL;
cudaMalloc(&R_c, XSIZE*YSIZE*sizeof(float));
int size_image = XSIZE*YSIZE;
int n_threads = 1;
int K = 1;
float *Bdata = NULL;
cudaMalloc(&Bdata, XSIZE*YSIZE*sizeof(float));
float *Gdata = NULL;
cudaMalloc(&Gdata, XSIZE*YSIZE*sizeof(float));
float *Rdata = NULL;
cudaMalloc(&Rdata, XSIZE*YSIZE*sizeof(float));
float *nValue = NULL;
cudaMalloc(&nValue, XSIZE*YSIZE*sizeof(float));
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
update_cluster<<<gridBlock,threadBlock>>>(cluster,centroid,B_c,G_c,R_c,size_image,n_threads,K,Bdata,Gdata,Rdata,nValue);
cudaDeviceSynchronize();
for (int loop_counter = 0; loop_counter < 2; ++loop_counter) {
update_cluster<<<gridBlock,threadBlock>>>(cluster,centroid,B_c,G_c,R_c,size_image,n_threads,K,Bdata,Gdata,Rdata,nValue);
cudaDeviceSynchronize();
}
for (int loop_counter = 0; loop_counter < 15; loop_counter++) {
update_cluster<<<gridBlock,threadBlock>>>(cluster,centroid,B_c,G_c,R_c,size_image,n_threads,K,Bdata,Gdata,Rdata,nValue);
cudaDeviceSynchronize();
}
cudaFree(cluster);
cudaFree(centroid);
cudaFree(B_c);
cudaFree(G_c);
cudaFree(R_c);
cudaFree(Bdata);
cudaFree(Gdata);
cudaFree(Rdata);
cudaFree(nValue);
}