#!/usr/bin/env python3
"""
Filter kernels_ptx.csv to keep only rows that exist in runtimes.csv.
Uses 'path', 'function', 'ptx_path' columns to match.

Usage:
    python filter_kernels_by_runtimes.py <kernels_ptx_file> [runtimes_file]
    
Default runtimes file: /home/zaineb/LS-CAT/need/merged_runtimes.csv
"""

import pandas as pd
import sys
from pathlib import Path


def main():
    if len(sys.argv) < 2:
        print("Usage: python filter_kernels_by_runtimes.py <kernels_ptx_file> [runtimes_file]")
        print("Example: python filter_kernels_by_runtimes.py data/kernel_list_with_ptx.csv")
        sys.exit(1)
    
    kernels_file = sys.argv[1]
    runtimes_file = sys.argv[2] if len(sys.argv) > 2 else "need/merged_runtimes.csv"
    
    print(f"[INFO] Reading runtimes: {runtimes_file}")
    runtimes = pd.read_csv(runtimes_file, dtype=str)
    
    print(f"[INFO] Reading kernels: {kernels_file}")
    kernels = pd.read_csv(kernels_file)
    
    print(f"\nOriginal kernels: {len(kernels)}")
    print(f"Original runtimes: {len(runtimes)}")
    
    # Extract unique (Repo, underdirectory, function) tuples from runtimes
    # Path format in runtimes: ./data/kernels/REPO/UNDERDIRECTORY/main.cu
    runtime_combos = set()
    
    if 'path' not in runtimes.columns:
        print(f"[ERROR] 'path' column not found in runtimes!")
        sys.exit(1)
    
    if 'function' not in runtimes.columns:
        print(f"[ERROR] 'function' column not found in runtimes!")
        sys.exit(1)
    
    for idx, row in runtimes.iterrows():
        path_val = str(row['path']).strip()
        func_val = str(row['function']).strip()
        
        # Parse path: ./data/kernels/REPO/UNDERDIRECTORY/main.cu
        parts = path_val.split('/')
        if len(parts) >= 5 and 'kernels' in parts:
            kernel_idx = parts.index('kernels')
            if kernel_idx + 2 < len(parts):
                try:
                    repo = str(int(parts[kernel_idx + 1])).strip()
                    subdir = str(int(parts[kernel_idx + 2])).strip()
                    combo = (repo, subdir, func_val)
                    runtime_combos.add(combo)
                except (ValueError, IndexError):
                    pass
    
    print(f"[INFO] Unique (Repo, underdirectory, function) in runtimes: {len(runtime_combos)}")
    
    # Filter kernels - keep only those in runtime_combos
    if 'Repo' not in kernels.columns or 'underdirectory' not in kernels.columns or 'function' not in kernels.columns:
        print(f"[ERROR] Required columns not found in kernels!")
        print(f"Available columns: {kernels.columns.tolist()}")
        sys.exit(1)
    
    # Create a boolean mask for rows to keep
    keep_rows = kernels.apply(
        lambda row: (str(int(row['Repo'])).strip(), str(int(row['underdirectory'])).strip(), str(row['function']).strip()) in runtime_combos,
        axis=1
    )
    
    kernels_filtered = kernels[keep_rows].copy()
    
    print(f"\n{'='*60}")
    print(f"FILTERING SUMMARY")
    print(f"{'='*60}")
    print(f"Original kernels: {len(kernels)}")
    print(f"Filtered kernels: {len(kernels_filtered)}")
    print(f"Rows removed: {len(kernels) - len(kernels_filtered)}")
    print(f"{'='*60}")
    
    # Save filtered kernels
    base, ext = kernels_file.rsplit('.', 1)
    output_file = f"{base}_CONCURRENTfiltered.{ext}"
    
    kernels_filtered.to_csv(output_file, index=False)
    print(f"\n[SUCCESS] Filtered kernels saved to: {output_file}")


if __name__ == "__main__":
    main()
