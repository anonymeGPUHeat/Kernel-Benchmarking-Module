import pandas as pd
import sys
from itertools import product

def analyze_profiling_gaps(csv_path, output_dir="./results_temp/"):
    """
    Analyze which kernel configurations (matrix size + block config) 
    were not profiled for each ptx_path.
    
    This helps identify incomplete profiling to avoid re-profiling 
    the same configs in future runs.
    
    Args:
        csv_path: Path to runtimes_raw_0.csv
        output_dir: Directory to save gap reports
    """
    print(f"[INFO] Reading {csv_path}...")
    df = pd.read_csv(csv_path, low_memory=False)
    
    total_rows = len(df)
    print(f"[INFO] Total rows in file: {total_rows}\n")
    
    # Filter out NaN/None values and convert to string for consistent sorting
    unique_matrices = sorted([str(m) for m in df['matrix'].dropna().unique()])
    unique_blocks = sorted([str(b) for b in df['blocks'].dropna().unique()])
    print(f"[INFO] Found {len(unique_matrices)} unique matrix sizes")
    print(f"[INFO] Found {len(unique_blocks)} unique block configs")
    print(f"[INFO] Expected configs per function: {len(unique_matrices)} × {len(unique_blocks)} = {len(unique_matrices) * len(unique_blocks)}\n")
    
    expected_configs = len(unique_matrices) * len(unique_blocks)
    # Create a mapping of (matrix, blocks) tuples to identify configs
    all_expected_configs = set(product(unique_matrices, unique_blocks))
    
    # Analyze by path combination (directory structure) for true uniqueness
    # path = kernel source location, which is more reliable than ptx_path
    unique_paths = df['path'].unique()
    unique_paths = sorted([p for p in unique_paths if pd.notna(p) and p != ''])
    unique_kernel_paths = len(unique_paths)
    
    # Also track ptx_paths for reference
    ptx_paths = df['ptx_path'].unique()
    ptx_paths = sorted([p for p in ptx_paths if pd.notna(p) and p != '' and p != 'nan'])
    
    print(f"[INFO] Found {unique_kernel_paths} unique KERNEL PATHS (source code locations)")
    print(f"[INFO] Found {len(ptx_paths)} unique PTX_PATHS (may include duplicates)")
    
    # Analyze ptx duplication: multiple ptx_paths pointing to same kernel
    duplicated_ptx = {}
    for path in unique_paths:
        df_path = df[df['path'] == path]
        ptx_for_path = set(df_path['ptx_path'].unique())
        ptx_for_path = {p for p in ptx_for_path if pd.notna(p) and p != '' and p != 'nan'}
        if len(ptx_for_path) > 1:
            duplicated_ptx[path] = ptx_for_path
    
    if duplicated_ptx:
        print(f"[INFO] Found {len(duplicated_ptx)} kernels with MULTIPLE ptx_paths\n")
    else:
        print(f"[INFO] No duplicate ptx_paths found\n") 
    gap_report = []
    zero_config_paths = []
    partial_paths = []
    complete_paths = []
    
    for kernel_path in unique_paths:
        df_path = df[df['path'] == kernel_path]
        
        # Find unique configs for this path
        path_configs = set()
        for _, row in df_path.iterrows():
            config = (str(row['matrix']), str(row['blocks']))
            path_configs.add(config)
        
        num_configs = len(path_configs)
        
        # Find missing configs
        missing_configs = all_expected_configs - path_configs
        num_missing = len(missing_configs)
        completion_pct = (num_configs / expected_configs * 100) if expected_configs > 0 else 0
        
        # Collect ptx info for this kernel
        ptx_refs = set(df_path['ptx_path'].dropna().unique())
        ptx_refs = {p for p in ptx_refs if p != '' and p != 'nan'}
        
        if num_configs == 0:
            zero_config_paths.append({
                'path': kernel_path,
                'functions': df_path['function'].unique().tolist(),
                'num_functions': df_path['function'].nunique(),
                'ptx_paths': list(ptx_refs),
                'num_ptx_refs': len(ptx_refs),
                'rows': len(df_path)
            })
        elif num_missing > 0:
            partial_paths.append({
                'path': kernel_path,
                'logged_configs': num_configs,
                'missing_configs': num_missing,
                'completion_pct': completion_pct,
                'unique_functions': df_path['function'].nunique(),
                'ptx_paths': list(ptx_refs),
                'num_ptx_refs': len(ptx_refs),
                'total_rows': len(df_path)
            })
            gap_report.append({
                'path': kernel_path,
                'logged_configs': num_configs,
                'missing_configs': num_missing,
                'missing_details': missing_configs,
                'ptx_paths': ptx_refs
            })
        else:
            complete_paths.append({
                'path': kernel_path,
                'ptx_paths': list(ptx_refs),
                'num_ptx_refs': len(ptx_refs),
                'total_rows': len(df_path)
            })
    
    # Print summary
    print(f"{'='*80}")
    print(f"[ANALYSIS] Profiling Gap Summary (By Kernel PATH)")
    print(f"{'='*80}\n")
    
    complete_count = len(complete_paths)
    partial_count = len(partial_paths)
    zero_count = len(zero_config_paths)
    total_kernels = unique_kernel_paths
    
    print(f"[COMPLETE] Kernels with all {expected_configs} configs: {complete_count}/{total_kernels} ({100*complete_count/total_kernels:.1f}%)")
    print(f"[PARTIAL]  Kernels with missing configs: {partial_count}/{total_kernels} ({100*partial_count/total_kernels:.1f}%)")
    print(f"[MISSING]  Kernels with 0 configs: {zero_count}/{total_kernels} ({100*zero_count/total_kernels:.1f}%)\n")
    
    print(f"[PTX DUPLICATION] Stats:")
    print(f"  Unique PTX paths: {len(ptx_paths)}")
    print(f"  Unique kernel paths: {unique_kernel_paths}")
    if len(ptx_paths) != unique_kernel_paths:
        print(f"  → {len(ptx_paths) - unique_kernel_paths} more PTX than kernels (duplication detected)")
    if duplicated_ptx:
        print(f"  → {len(duplicated_ptx)} kernels have multiple PTX references\n")
    else:
        print(f"  → 1:1 mapping between PTX and kernels\n")
    
    if zero_config_paths:
        print(f"{'='*80}")
        print(f"[WARNING] Kernels with 0 profiled configs:")
        print(f"{'='*80}")
        for item in zero_config_paths:
            print(f"  Path: {item['path']}")
            print(f"    Functions: {item['num_functions']}")
            print(f"    PTX references: {item['num_ptx_refs']}")
            print(f"    Rows: {item['rows']}")
            if item['ptx_paths']:
                print(f"    PTX paths: {', '.join(item['ptx_paths'][:2])}{'...' if len(item['ptx_paths']) > 2 else ''}")
            print()
    
    if partial_paths:
        print(f"{'='*80}")
        print(f"[WARNING] Kernels with incomplete config coverage:")
        print(f"{'='*80}")
        # Sort by completion percentage
        partial_paths_sorted = sorted(partial_paths, key=lambda x: x['completion_pct'])
        for item in partial_paths_sorted[:20]:  # Show top 20 worst
            print(f"  Path: {item['path']}")
            print(f"    Completion: {item['logged_configs']}/{expected_configs} ({item['completion_pct']:.1f}%)")
            print(f"    Missing: {item['missing_configs']} configs")
            print(f"    PTX references: {item['num_ptx_refs']}")
            if item['ptx_paths']:
                print(f"    PTX paths: {', '.join(item['ptx_paths'][:2])}{'...' if len(item['ptx_paths']) > 2 else ''}")
            print()
        
        if len(partial_paths) > 20:
            print(f"  ... and {len(partial_paths) - 20} more kernels with partial coverage\n")
    
    # Save detailed gap report
    if gap_report or zero_config_paths:
        gap_output = output_dir + "profiling_gaps_detailed.csv"
        
        gap_data = []
        for item in gap_report:
            for config in item['missing_details']:
                gap_data.append({
                    'kernel_path': item['path'],
                    'ptx_refs': ','.join(item['ptx_paths']),
                    'matrix_size': config[0],
                    'block_config': config[1],
                    'logged_configs': item['logged_configs'],
                    'total_missing': item['missing_configs']
                })
        
        if gap_data:
            gap_df = pd.DataFrame(gap_data)
            gap_df.to_csv(gap_output, index=False)
            print(f"[INFO] Detailed gaps saved to: {gap_output}")
    
    # Save zero-config kernels report
    if zero_config_paths:
        zero_output = output_dir + "zero_config_kernels.csv"
        zero_df = pd.DataFrame(zero_config_paths)
        # Convert lists to strings for CSV
        zero_df['functions'] = zero_df['functions'].apply(lambda x: ','.join(x) if isinstance(x, list) else x)
        zero_df['ptx_paths'] = zero_df['ptx_paths'].apply(lambda x: ','.join(x) if isinstance(x, list) else x)
        zero_df.to_csv(zero_output, index=False)
        print(f"[INFO] Zero-config kernels saved to: {zero_output}")
    
    # Save partial coverage summary (by KERNEL PATH)
    if partial_paths:
        partial_output = output_dir + "partial_coverage_kernels.csv"
        partial_df = pd.DataFrame(partial_paths)
        # Convert lists to strings for CSV
        partial_df['ptx_paths'] = partial_df['ptx_paths'].apply(lambda x: ','.join(x) if isinstance(x, list) else x)
        partial_df = partial_df.sort_values('completion_pct')
        partial_df.to_csv(partial_output, index=False)
        print(f"[INFO] Partial coverage summary saved to: {partial_output}")
    
    # Save PTX duplication analysis
    if duplicated_ptx:
        ptx_dup_output = output_dir + "ptx_duplication_analysis.csv"
        ptx_dup_data = []
        for kernel_path, ptx_set in duplicated_ptx.items():
            ptx_dup_data.append({
                'kernel_path': kernel_path,
                'num_ptx_refs': len(ptx_set),
                'ptx_references': ','.join(sorted(ptx_set))
            })
        ptx_dup_df = pd.DataFrame(ptx_dup_data)
        ptx_dup_df = ptx_dup_df.sort_values('num_ptx_refs', ascending=False)
        ptx_dup_df.to_csv(ptx_dup_output, index=False)
        print(f"[INFO] PTX duplication analysis saved to: {ptx_dup_output}")
    
    print(f"\n{'='*80}")
    print(f"[INFO] Analysis complete!")
    print(f"{'='*80}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python analyze_profiling_gaps.py <runtimes_csv> [output_dir]")
        print("Example: python analyze_profiling_gaps.py ../results_temp/runtimes_raw_0.csv ../results_temp/")
        sys.exit(1)
    
    input_csv = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "./results_temp/"
    
    analyze_profiling_gaps(input_csv, output_dir)
