#define MASK_WIDTH 9
__global__ void Convolution_2D_tiled_noSmem(unsigned char* imgInput,unsigned char* imgOutput,float* mask,int height, int width, int channels)
{
    for (unsigned long long ls_cat_iter_20 = 0; ls_cat_iter_20 < 10ULL; ++ls_cat_iter_20) {
        int Row, Col, filterRow, filterCol;
        int rows = threadIdx.x + blockIdx.x * blockDim.x;
        int cols = threadIdx.y + blockIdx.y * blockDim.y;
        float sum = 0;
        Row = rows - MASK_WIDTH / 2;
        Col = cols - MASK_WIDTH / 2;
        for (int c = 0; c < channels; c++)
        {
            sum = 0;
            for (int i = 0; i < MASK_WIDTH; i++)
            {
                for (int j = 0; j < MASK_WIDTH; j++)
                {
                    filterRow = Row + i;
                    filterCol = Col + j;
                    if ((filterRow >= 0) && (filterRow < height) &&
                        (filterCol >= 0) && (filterCol < width))
                    {
                        sum += imgInput[(filterRow * height + filterCol) * channels + c]
                             * mask[i * MASK_WIDTH + j];
                    }
                    else { sum = 0; }
                }
            }
            imgOutput[(rows * width + cols) * channels + c] = (unsigned char)sum;
        }
    }
}