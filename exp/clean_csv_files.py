#!/usr/bin/env python3
import os
import sys
import pandas as pd
from pathlib import Path


def extract_error_ptx_paths(input_file):
    """
    Extract ptx_path values from error rows in runtimes.csv.
    Error rows contain patterns like TIMEOUT, ERROR, FAILED, CRASH, SEGFAULT.
    
    Args:
        input_file: Path to runtimes CSV file
    
    Returns:
        set: Set of ptx_path values from error rows
    """
    print(f"\nExtracting error ptx_paths from runtimes: {input_file}")
    
    df = pd.read_csv(input_file, dtype=str)
    total_rows = len(df)
    
    error_patterns = ['TIMEOUT', 'ERROR', 'FAILED', 'CRASH', 'SEGFAULT']
    
    # Identify error rows
    error_mask = pd.Series([False] * len(df), index=df.index)
    
    for col in df.columns:
        for pattern in error_patterns:
            if df[col].dtype == 'object':
                error_mask |= df[col].astype(str).str.contains(
                    pattern, case=False, na=False
                )
    
    error_rows = df[error_mask]
    error_count = len(error_rows)
    
    # Find ptx_path column and extract values from error rows
    # ptx_path typically contains 'results/ptx/' and ends with .ptx
    error_ptx_paths = set()
    
    for col in df.columns:
        if 'ptx' in col.lower():
            for val in error_rows[col]:
                if pd.notna(val) and isinstance(val, str) and '.ptx' in val:
                    error_ptx_paths.add(val.strip())
    
    print(f"Total rows: {total_rows}")
    print(f"Error rows: {error_count}")
    print(f"Error ptx_paths extracted: {len(error_ptx_paths)}")
    
    return error_ptx_paths


def clean_kernel_list_by_error_kernels(input_file, error_ptx_paths, output_file=None):
    """
    Remove rows from kernel_list.
    Step 1: Remove rows with missing/empty ptx_path
    Step 2: Remove rows with error ptx_paths
    
    Args:
        input_file: Path to kernel_list CSV file
        error_ptx_paths: Set of ptx_paths to remove
        output_file: Path to output file
    
    Returns:
        tuple: (original_count, rows_removed_missing_ptx, rows_removed_error_ptx, cleaned_count)
    """
    if output_file is None:
        base, ext = os.path.splitext(input_file)
        output_file = f"{base}_cleaned{ext}"
    
    print(f"\nCleaning kernel list: {input_file}")
    print(f"Output file: {output_file}")
    
    df = pd.read_csv(input_file)
    original_count = len(df)
    
    # Check required columns
    if 'ptx_path' not in df.columns:
        print(f"WARNING: 'ptx_path' column not found. Available columns: {df.columns.tolist()}")
        return original_count, 0, 0, original_count
    
    # Step 1: Filter out rows with missing/empty ptx_path
    df_filtered = df[
        (df['ptx_path'].notna()) & 
        (df['ptx_path'] != '') & 
        (df['ptx_path'] != 'nan')
    ].copy()
    rows_removed_missing_ptx = original_count - len(df_filtered)
    
    # Step 2: Remove rows with error ptx_paths
    df_cleaned = df_filtered[~df_filtered['ptx_path'].isin(error_ptx_paths)].copy()
    rows_removed_error_ptx = len(df_filtered) - len(df_cleaned)
    cleaned_count = len(df_cleaned)
    
    df_cleaned.to_csv(output_file, index=False)
    
    total_rows_removed = original_count - cleaned_count
    print(f"Original rows: {original_count}")
    print(f"Step 1 - Rows with missing/empty ptx_path removed: {rows_removed_missing_ptx}")
    print(f"Step 2 - Rows with error ptx_paths removed: {rows_removed_error_ptx}")
    print(f"Total rows removed: {total_rows_removed}")
    print(f"Cleaned rows: {cleaned_count}")
    
    return original_count, rows_removed_missing_ptx, rows_removed_error_ptx, cleaned_count


def main():

    base_path = Path(__file__).parent.parent  
    kernel_list_file = base_path / 'data' / 'kernel_list_with_ptx_CONCURRENTfiltered.csv'
    runtimes_file = base_path / 'need' / 'FULL_ISOLATION_RUNTIMES_LOGS.csv'
    
    output_dir = base_path / 'need' / 'cleaned'
    output_dir.mkdir(exist_ok=True)
    
    # Step 1: Extract error ptx_paths from runtimes.csv (don't modify it)
    error_ptx_paths = set()
    if runtimes_file.exists():
        error_ptx_paths = extract_error_ptx_paths(str(runtimes_file))
    else:
        print(f"WARNING: Runtimes file not found: {runtimes_file}")

    # Step 2: Clean kernel list
    total_original_kernels = 0
    missing_ptx_count = 0
    error_ptx_count = 0
    total_cleaned_kernels = 0
    
    if kernel_list_file.exists():
        output_kernel = output_dir / 'kernel_list_with_ptx_cleaned.csv'
        orig, missing_ptx, error_ptx, cleaned = clean_kernel_list_by_error_kernels(
            str(kernel_list_file), error_ptx_paths, str(output_kernel)
        )
        total_original_kernels = orig
        missing_ptx_count = missing_ptx
        error_ptx_count = error_ptx
        total_cleaned_kernels = cleaned
    else:
        print(f"WARNING: Kernel list file not found: {kernel_list_file}")
    
    print("\n" + "="*60)
    print("CLEANING SUMMARY")
    print("="*60)
    print(f"Error ptx_paths found: {len(error_ptx_paths)}")
    if total_original_kernels > 0:
        print(f"Kernel list: {total_original_kernels} → {total_cleaned_kernels} "
              f"({total_original_kernels - total_cleaned_kernels} removed)")
    print("="*60)


if __name__ == "__main__":
    main()
