"""
Verify that the NCU CSV -> runtimes CSV mapping is correct.
Profiles kernel ARR_ADDC for matrix 0 only (240x240), parses the NCU output,
and cross-checks Block Size from NCU against what Python assigns.
"""
import pandas as pd
import subprocess
import os
import sys
sys.path.insert(0, './preprocess')
from common import parse_ncu_csv
from config import BLOCK_CONFIGS, NUM_PROFILED_RUNS, NCU_METRICS, MATRIX_SIZES

# Config
KERNEL_PATH = "./data/kernels/12499/2/main.cu"
FUNCTION = "ARR_ADDC"
BIN_FILE = "./bin/verify.out"
NCU_OUTPUT = "./results_temp/ncu_verify.csv"
MATRIX_IDX = 0  # Just test matrix 0: (240,240)
DEVICE_ID = 0

# Step 1: Compile
print("=" * 80)
print("STEP 1: Compile")
print("=" * 80)
flags = "-gencode=arch=compute_87,code=sm_87"
compile_cmd = f"nvcc {flags} {KERNEL_PATH} -o {BIN_FILE}"
result = subprocess.run(compile_cmd, shell=True, capture_output=True, text=True)
if result.returncode != 0:
    print(f"Compilation failed:\n{result.stderr}")
    sys.exit(1)
print("Compilation successful\n")

# Step 2: Profile with NCU (1 matrix only = 195 launches)
print("=" * 80)
print(f"STEP 2: Profile matrix {MATRIX_IDX} ({MATRIX_SIZES[MATRIX_IDX]})")
print("=" * 80)
ncu_metrics = ",".join(NCU_METRICS)
ncu_cmd = (
    f'sudo $(which ncu) '
    f'--metrics {ncu_metrics} '
    f'--profile-from-start off '
    f'--csv '
    f'--log-file "{os.path.abspath(NCU_OUTPUT)}" '
    f'"{BIN_FILE}" {MATRIX_IDX} {MATRIX_IDX+1}'
)
print(f"Running: {ncu_cmd}\n")
result = subprocess.run(ncu_cmd, shell=True, capture_output=True, text=True, timeout=300)
print(f"NCU exit code: {result.returncode}")
if result.stderr:
    # Show non-PROF lines
    for line in result.stderr.split('\n'):
        if line.strip() and not line.startswith('==PROF=='):
            print(f"  STDERR: {line}")

# Step 3: Parse NCU CSV
print("\n" + "=" * 80)
print("STEP 3: Parse NCU output")
print("=" * 80)
if not os.path.exists(NCU_OUTPUT):
    print(f"ERROR: NCU output file not found: {NCU_OUTPUT}")
    sys.exit(1)

# Read raw CSV to extract Block Size per launch ID
with open(NCU_OUTPUT, 'r') as f:
    lines = f.readlines()
csv_start = 0
for i, line in enumerate(lines):
    if line.startswith('"ID"'):
        csv_start = i
        break

import io
raw_df = pd.read_csv(io.StringIO(''.join(lines[csv_start:])))
print(f"Total rows in NCU CSV: {len(raw_df)}")
print(f"Unique launch IDs: {raw_df['ID'].nunique()}")

# Get Block Size per launch ID (every row for the same ID has the same Block Size)
ncu_block_sizes = raw_df.groupby('ID')['Block Size'].first().reset_index()
ncu_block_sizes = ncu_block_sizes.sort_values('ID')
print(f"\nNCU Launch ID -> Block Size (first 30):")
for _, row in ncu_block_sizes.head(30).iterrows():
    print(f"  Launch {int(row['ID']):3d}: Block Size = {row['Block Size']}")

# Also parse with our parse_ncu_csv function
ncu_results = parse_ncu_csv(NCU_OUTPUT)
print(f"\nparse_ncu_csv returned {len(ncu_results)} launches")

# Step 4: Simulate Python mapping (same logic as common.py)
print("\n" + "=" * 80)
print("STEP 4: Simulate Python mapping & cross-check")
print("=" * 80)

num_blocks = len(BLOCK_CONFIGS)
runs_per_config = NUM_PROFILED_RUNS
expected_launches = num_blocks * runs_per_config
print(f"Expected: {num_blocks} blocks × {runs_per_config} runs = {expected_launches} launches")
print(f"Actual:   {len(ncu_results)} launches")

errors = 0
launch_idx = 0
print(f"\n{'Launch':>7} | {'run_id':>6} | {'Python Block':>15} | {'NCU Block Size':>20} | {'NCU Grid Size':>20} | {'Match':>5}")
print("-" * 90)

for block_idx in range(num_blocks):
    block_config = tuple(BLOCK_CONFIGS[block_idx])
    python_block_str = f"({block_config[0]}, {block_config[1]})"
    
    for run_num in range(min(runs_per_config, len(ncu_results) - launch_idx)):
        if launch_idx >= len(ncu_results):
            break
        metrics = ncu_results[launch_idx]
        ncu_block = metrics['block_size']
        ncu_grid = metrics.get('grid_size', '?')
        
        # Parse NCU block size "(BLOCKX, BLOCKY, 1)" -> extract BLOCKX, BLOCKY
        # NCU format: "(1, 1024, 1)" 
        ncu_parts = ncu_block.strip('()').split(',')
        ncu_bx = int(ncu_parts[0].strip())
        ncu_by = int(ncu_parts[1].strip())
        
        # Python assigns BLOCKX=block_config[0], BLOCKY=block_config[1]
        # threadBlock(BLOCKX, BLOCKY) -> NCU Block Size should be (BLOCKX, BLOCKY, 1)
        match = (ncu_bx == block_config[0] and ncu_by == block_config[1])
        
        if not match:
            errors += 1
        
        # Print first 2 and last 1 run per block, or all mismatches
        if run_num < 2 or run_num == runs_per_config - 1 or not match:
            marker = "✓" if match else "✗ MISMATCH"
            print(f"{launch_idx:7d} | {run_num:6d} | {python_block_str:>15} | {ncu_block:>20} | {ncu_grid:>20} | {marker}")
        elif run_num == 2:
            print(f"{'...':>7} | {'...':>6} | {'...':>15} | {'...':>20} | {'...':>20} | ...")
        
        launch_idx += 1

print("-" * 90)
print(f"\nTotal launches checked: {launch_idx}")
print(f"Mismatches: {errors}")

if errors == 0:
    print("\n✓✓✓ MAPPING IS CORRECT ✓✓✓")
    print("Every (launch_idx → block_config, run_id) triplet matches the NCU Block Size.")
else:
    print(f"\n✗✗✗ MAPPING HAS {errors} ERRORS ✗✗✗")
    print("The Python code assigns wrong block configs to some launches!")

# Step 5: Also verify against existing runtimes_raw_0.csv
print("\n" + "=" * 80)
print("STEP 5: Cross-check with existing runtimes_raw_0.csv")
print("=" * 80)
runtimes_path = "./results_temp/runtimes_raw_0.csv"
if os.path.exists(runtimes_path):
    rt = pd.read_csv(runtimes_path, low_memory=False)
    arr_addc = rt[(rt['function'] == 'ARR_ADDC') & (rt['matrix'] == str((240, 240)))]
    print(f"ARR_ADDC rows for matrix (240,240): {len(arr_addc)}")
    if len(arr_addc) > 0:
        print(f"\nBlock configs in runtimes CSV:")
        for blocks, group in arr_addc.groupby('blocks'):
            runs = sorted(group['run_id'].unique())
            print(f"  {blocks}: {len(group)} rows, run_ids = {runs[0]}..{runs[-1]}")
else:
    print("No runtimes_raw_0.csv found")

# Cleanup
try:
    os.remove(NCU_OUTPUT)
    os.remove(BIN_FILE)
except:
    pass
