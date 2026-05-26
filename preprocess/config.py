"""
Configuration file for kernel benchmarking pipeline
"""

# NCU profiling configuration
'''
lts__t_sector_op_read_hit_rate.pct,lts__t_sector_op_write_hit_rate.pct,lts__t_sectors.sum,lts__d_sectors.sum,lts__d_sectors_fill_device.sum,lts__d_sectors_fill_sysmem.sum,lts__t_sectors_op_read_lookup_miss.sum,lts__t_sectors_op_write_lookup_miss.sum,l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum,l1tex__m_l1tex2xbar_write_sectors.sum,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.pct,smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.pct,sm__cycles_elapsed.sum,smsp__inst_executed.sum,gpu__time_active
'''
NCU_METRICS = [
    'lts__t_sector_op_read_hit_rate.ratio',
    'lts__t_sector_op_write_hit_rate.ratio',
    'lts__t_sectors.sum',
    #'lts__d_sectors.sum',
    #'lts__d_sectors_fill_device.sum', #Data filled in L2 from device memory (DRAM)
    #'lts__d_sectors_fill_sysmem.sum',
    #'lts__t_sectors_op_read_lookup_miss.sum',
    #'lts__t_sectors_op_write_lookup_miss.sum', #toujours 0
    'lts__t_sectors_lookup_miss.sum',
    'lts__t_requests_aperture_device.sum',
    'l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.ratio', #l1 efficiency
    'l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum', #l1 traffic
    'l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum', #this to be normalized on l1 traffic
    'l1tex__m_l1tex2xbar_write_sectors.sum',
    'smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.pct', #memory stalls
    'smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.pct', #to prove stalls are memory not ALU
    'smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.pct', # memory throttle
    'sm__cycles_elapsed.sum', #execution time
    #'sm__cycles_elapsed.avg',#per sm
    'smsp__inst_executed.sum',# total instructions executed
    'smsp__warps_active',
    'smsp__issue_active',
    'gpu__time_active',
    'gpu__time_duration' # actual kernel execution time
]



# Execution configuration
NUM_WARMUP_RUNS = 2      # Number of warmup kernel launches (not profiled)
NUM_PROFILED_RUNS = 15   # Number of profiled kernel launches
TOTAL_RUNS = NUM_WARMUP_RUNS + NUM_PROFILED_RUNS  # Total kernel launches per block config

# Matrix sizes for benchmarking (width, height)
MATRIX_SIZES = [
    [240, 240],
    [496, 496],
    [784, 784],
    [1016, 1016],
    [1232, 1232],
    [1680, 1680],
    [2024, 2024]
]
'''
# Block configurations (BLOCKX, BLOCKY) - must have BLOCKX * BLOCKY <= 1024 for sm_87
BLOCK_CONFIGS = [
    [1, 1024],
    [2, 512],
    [4, 256],
    [8, 128],
    [16, 64],
    [32, 32],
    [64, 16],
    [128, 8],
    [256, 4],
    [4, 128],
    [8, 64],
    [1024, 1],
    [512, 2],
]

'''
BLOCK_CONFIGS = [
    [1, 1024],
   # [2, 512],
    [4, 256],
    [8, 128],
    [16, 64],
    [32, 32],
   # [64, 16],
   # [128, 8],
   # [256, 4],
    #[4, 128],
    #[8, 64],
    #[1024, 1],
    #[512, 2],
]



NUM_BLOCKS = len(BLOCK_CONFIGS)
NUM_MATRICES = len(MATRIX_SIZES)

DATA_PATH = "./data/"
RESULTS_PATH = "./results_evaluation_final/con/"
BIN_PATH = "./bin/"

KERNEL_LIST_FILE = "evaluation_crafted.csv"


# contention vars
ENEMY_BINARY_PATH = "./bin/green_enemy"
ENEMY_WARMUP_SLEEP = 3
SM_SPLIT_MIN_COUNT = 5
CUDA_MPS_PIPE_DIRECTORY = "/tmp/nvidia-mps"
CUDA_MPS_LOG_DIRECTORY  = "/tmp/nvidia-log"
 
