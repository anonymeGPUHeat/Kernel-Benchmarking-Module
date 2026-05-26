// conv3d_tiled.cu — Block-size-agnostic tiled 3D convolution
// Dynamic shared memory halo tile; works with any (BLOCKX, BLOCKY, 1) config.

#define KERNEL_SIZE  3
#define KERNEL_RADIUS (KERNEL_SIZE / 2)

__constant__ float d_kernel[KERNEL_SIZE * KERNEL_SIZE * KERNEL_SIZE];

extern "C" __global__ void conv3d_tiled(
    const float* __restrict__ input,
    float*       __restrict__ output,
    int width,    // X dimension
    int height,   // Y dimension
    int depth)    // Z dimension
{
    // Shared memory layout: (BX+2R) * (BY+2R) * (BZ+2R) floats
    // where R = KERNEL_RADIUS
    extern __shared__ float smem[];

    const int BX = blockDim.x;
    const int BY = blockDim.y;
    const int BZ = blockDim.z;   // always 1 in our launch config

    const int tileW = BX + 2 * KERNEL_RADIUS;
    const int tileH = BY + 2 * KERNEL_RADIUS;
    const int tileD = BZ + 2 * KERNEL_RADIUS;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tz = threadIdx.z;

    const int col = blockIdx.x * BX + tx;
    const int row = blockIdx.y * BY + ty;
    const int dep = blockIdx.z * BZ + tz;

    const int startCol = blockIdx.x * BX - KERNEL_RADIUS;
    const int startRow = blockIdx.y * BY - KERNEL_RADIUS;
    const int startDep = blockIdx.z * BZ - KERNEL_RADIUS;

    // ── Load shared memory with halo (each thread covers multiple elements) ──
    for (int k = tz; k < tileD; k += BZ) {
        for (int j = ty; j < tileH; j += BY) {
            for (int i = tx; i < tileW; i += BX) {
                int inDep = startDep + k;
                int inRow = startRow + j;
                int inCol = startCol + i;
                if (inDep >= 0 && inDep < depth &&
                    inRow >= 0 && inRow < height &&
                    inCol >= 0 && inCol < width)
                    smem[k * tileH * tileW + j * tileW + i] =
                        input[inDep * height * width + inRow * width + inCol];
                else
                    smem[k * tileH * tileW + j * tileW + i] = 0.0f;
            }
        }
    }
    __syncthreads();

    // ── Compute convolution ──────────────────────────────────────────────
    if (col < width && row < height && dep < depth) {
        float sum = 0.0f;
        for (int kz = 0; kz < KERNEL_SIZE; ++kz)
            for (int ky = 0; ky < KERNEL_SIZE; ++ky)
                for (int kx = 0; kx < KERNEL_SIZE; ++kx)
                    sum += smem[(tz + kz) * tileH * tileW +
                                (ty + ky) * tileW +
                                (tx + kx)]
                         * d_kernel[kz * KERNEL_SIZE * KERNEL_SIZE +
                                    ky * KERNEL_SIZE + kx];
        output[dep * height * width + row * width + col] = sum;
    }
}