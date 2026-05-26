// conv2d_tiled.cu — Block-size-agnostic tiled 2D convolution
// Uses dynamic shared memory so any (BLOCKX, BLOCKY) from the driver works.
// The shared tile includes a halo of (KERNEL_SIZE/2) on each side.

#define KERNEL_SIZE 3
#define KERNEL_RADIUS (KERNEL_SIZE / 2)

__constant__ float d_kernel[KERNEL_SIZE * KERNEL_SIZE];

extern "C" __global__ void conv2d_tiled(
    const float* __restrict__ input,
    float*       __restrict__ output,
    int width,
    int height)
{
    // Dynamic shared memory:
    // tile dimensions = (blockDim.x + 2*KERNEL_RADIUS) * (blockDim.y + 2*KERNEL_RADIUS)
    extern __shared__ float smem[];

    const int BX = blockDim.x;
    const int BY = blockDim.y;
    const int tileW = BX + 2 * KERNEL_RADIUS;   // shared tile width
    const int tileH = BY + 2 * KERNEL_RADIUS;   // shared tile height

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Output pixel this thread is responsible for
    const int col = blockIdx.x * BX + tx;
    const int row = blockIdx.y * BY + ty;

    // Top-left corner of the input region this block covers (with halo)
    const int startCol = blockIdx.x * BX - KERNEL_RADIUS;
    const int startRow = blockIdx.y * BY - KERNEL_RADIUS;

    // ── Load shared memory (each thread may load multiple halo elements) ──
    for (int j = ty; j < tileH; j += BY) {
        for (int i = tx; i < tileW; i += BX) {
            int inRow = startRow + j;
            int inCol = startCol + i;
            if (inRow >= 0 && inRow < height && inCol >= 0 && inCol < width)
                smem[j * tileW + i] = input[inRow * width + inCol];
            else
                smem[j * tileW + i] = 0.0f;   // zero-padding
        }
    }
    __syncthreads();

    // ── Compute convolution for this output pixel ──
    if (row < height && col < width) {
        float sum = 0.0f;
        for (int ky = 0; ky < KERNEL_SIZE; ++ky)
            for (int kx = 0; kx < KERNEL_SIZE; ++kx)
                sum += smem[(ty + ky) * tileW + (tx + kx)]
                     * d_kernel[ky * KERNEL_SIZE + kx];
        output[row * width + col] = sum;
    }
}