#define MASK_WIDTH 9
#define HALO      (MASK_WIDTH / 2)
#define MAX_BDX   32
#define MAX_BDY   32
#define SMEM_ROWS (MAX_BDX + MASK_WIDTH - 1)
#define SMEM_COLS (MAX_BDY + MASK_WIDTH - 1)
__constant__ float d_mask_const[MASK_WIDTH * MASK_WIDTH];
__global__ void Convolution_2D_tiled_smem_const(const unsigned char* __restrict__ imgInput,unsigned char* __restrict__ imgOutput,int height, int width, int channels)
{
    __shared__ float tile[SMEM_ROWS][SMEM_COLS];
    int tx   = threadIdx.x;
    int ty   = threadIdx.y;
    int rows = blockIdx.x * blockDim.x + tx;
    int cols = blockIdx.y * blockDim.y + ty;
    int in_row0 = blockIdx.x * blockDim.x - HALO;
    int in_col0 = blockIdx.y * blockDim.y - HALO;
    int smem_rows = blockDim.x + MASK_WIDTH - 1;
    int smem_cols = blockDim.y + MASK_WIDTH - 1;

    for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 10ULL; ++ls_cat_iter_20) {
        for (int c = 0; c < channels; c++)
        {
            for (int i = tx; i < smem_rows; i += blockDim.x)
            {
                for (int j = ty; j < smem_cols; j += blockDim.y)
                {
                    int r   = in_row0 + i;
                    int col = in_col0 + j;
                    if (r >= 0 && r < height && col >= 0 && col < width)
                        tile[i][j] = (float)imgInput[(r * width + col) * channels + c];
                    else
                        tile[i][j] = 0.f;
                }
            }
            __syncthreads();
            if (rows < height && cols < width)
            {
                float sum = 0.f;
                #pragma unroll
                for (int i = 0; i < MASK_WIDTH; i++)
                {
                    #pragma unroll
                    for (int j = 0; j < MASK_WIDTH; j++)
                    {
                        sum += tile[tx + i][ty + j]
                             * d_mask_const[i * MASK_WIDTH + j];
                    }
                }
                imgOutput[(rows * width + cols) * channels + c] =
                    (unsigned char)fminf(fmaxf(sum, 0.f), 255.f);
            }
            __syncthreads();
        }
    }
}