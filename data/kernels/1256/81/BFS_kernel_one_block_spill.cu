#include "includes.h"
__global__ void BFS_kernel_one_block_spill( volatile unsigned int *frontier, unsigned int frontier_len, volatile unsigned int *cost, volatile int *visited, unsigned int *edgeArray, unsigned int *edgeArrayAux, unsigned int numVertices, unsigned int numEdges, volatile unsigned int *frontier_length, const unsigned int max_mem) {
  for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 20ULL; ++ls_cat_iter_20) {
 ; 
  }
}