#include "includes.h"

using namespace std;


__global__ void AddIntsCUDA(int* a, int* b, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {  // Only process valid elements
        for (int i = 0; i < 12000000; i++) {
            a[idx] += b[idx];  // Each thread works on its OWN element
        }
    }
}
