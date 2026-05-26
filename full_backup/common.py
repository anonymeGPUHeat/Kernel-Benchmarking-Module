import pandas as pd
import subprocess
import time
import datetime
import os
import platform

def parse_ncu_csv(csv_path):
    try:
        with open(csv_path, 'r') as f:
            lines = f.readlines()
        #find where csv header starts (after ==PROF== lines) 
        csv_start = 0
        for i, line in enumerate(lines):
            if line.startswith('"ID"'):
                csv_start = i
                break
        if csv_start == 0 and not lines[0].startswith('"ID"'):
            print(f"[ERROR PARSE] No CSV header found in {csv_path}")
            return []
        import io
        clean_csv = ''.join(lines[csv_start:])
        df = pd.read_csv(io.StringIO(clean_csv))
        #group by kernel launch ID to aggregate metrics
        kernel_launches = {}
        for idx, row in df.iterrows():
            launch_id = row['ID']
            metric_name = row['Metric Name']
            metric_value = row['Metric Value']
            #parse metric value (handle European number format: comma=decimal, space=thousands)
            if isinstance(metric_value, str):
                #european format: "73,80" or "112 032" or "2 792,26"
                metric_value = metric_value.replace(' ', '')  
                metric_value = metric_value.replace(',', '.')  # Replace decimal comma with dot
                try:
                    metric_value = float(metric_value)
                except:
                    metric_value = None
            #initialize launch entry if doesn't exist
            if launch_id not in kernel_launches:
                kernel_launches[launch_id] = {
                    'block_size': row['Block Size'],
                    'grid_size': row['Grid Size']
                }
            #store metric with its actual name
            kernel_launches[launch_id][metric_name] = metric_value
        
        results = [kernel_launches[i] for i in sorted(kernel_launches.keys())] 
        return results  
    except Exception as e:
        print(f"[ERROR PARSE] Failed to parse NCU CSV: {e}")
        import traceback
        traceback.print_exc()
        return []


def run_file_with_ncu(path:str, function, run_times, device_id, flags, matrix_len, ncu_metrics,ptx_path=''):
    timestamp_start = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"[TIMESTAMP] Starting kernel: {function} at {timestamp_start}\n")
    bin_path = "./bin/"
    if platform.system() == "Windows":
        bin_file = os.path.join(bin_path, f"{device_id}.exe")
    else:
        bin_file = os.path.join(bin_path, f"{device_id}.out")
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Compiling...")
    compile_cmd = f"nvcc {flags} {path} -o {bin_file}"
    proc = subprocess.Popen(compile_cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE, shell=True, universal_newlines=True)
    (out, err) = proc.communicate()
    if proc.returncode != 0:
        print(f"[ERROR] Compilation failed at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"STDERR:\n{err}")
        error_row = {'path': path, 'function': function, 'run_id': -1, 'blocks': None, 'matrix': None, 'ptx_path': ptx_path}
        new_row = pd.DataFrame([error_row])
        return pd.concat([run_times, new_row], ignore_index=True)
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Compilation successful")
    
    matrices = [[240,240],[496,496],[784,784],[1016,1016],[1232,1232],[1680,1680],[2024,2024]]
    '''
    int blocks_[13][2] = {
    {1,1024}, {2,512}, {4,256}, {8,128}, {16,64},
    {32,32}, {64,16}, {128,8}, {256,4}, {512,2},
    {1024,1}, {4,128}, {8,64}
};
    '''
    #blocks = [[16,512], [16,384], [8,768], [8,512], [4,1024],[112,32], [112,16], [64,128], [48,128], [32,256],[16,256], [8,1024], [1,1024]]
    blocks = [[1,1024], [2,512], [4,256], [8,128], [16,64],[32,32], [64,16], [128,8], [256,4], [512,2],[1024,1], [4,128], [8,64]]
    num_blocks = 13
    runs_per_config = 15# profiled runs per config
    
    # Loop through each matrix and block combination
    for matrix_idx in range(int(matrix_len)):
        matrix_size = tuple(matrices[matrix_idx])
        print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] Processing matrix {matrix_idx+1}/{matrix_len}: {matrix_size}")
        
        for block_idx in range(num_blocks):
            block_config = tuple(blocks[block_idx])
            print(f"  [{datetime.datetime.now().strftime('%H:%M:%S')}] Block {block_idx+1}/{num_blocks}: {block_config}")
            
            ncu_output = os.path.abspath(f"./results_temp/ncu_temp_{device_id}_{function}_m{matrix_idx}_b{block_idx}.csv")
            # NCU: skip 3 warmup launches, profile remaining 4 runs
            ncu_cmd = (
                f'sudo $(which ncu) '
                f'--metrics {ncu_metrics} '
                f'--launch-skip 3 '
                f'--csv '
                f'--log-file "{ncu_output}" '
                f'"{bin_file}" {matrix_idx} {block_idx}'
            )
            
            try:
                ncu_start_time = time.time()
                proc = subprocess.Popen(ncu_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=True, universal_newlines=True)
                (out, err) = proc.communicate()
                ncu_elapsed = time.time() - ncu_start_time
                
                # Debug: Always show first block's full output
                if block_idx == 0:
                    print(f"    [DEBUG] Full stderr:\n{err[:1000]}")
                    print(f"    [DEBUG] Full stdout:\n{out[:500]}")
                
                if proc.returncode != 0:
                    print(f"    [NCU ERROR] Return code: {proc.returncode}")
                if err:
                    err_lines = [l for l in err.split('\n') if l.strip() and not l.startswith('==PROF==')]
                    if err_lines:
                        print(f"    [NCU STDERR] {err_lines[:10]}")
                if out and '[EXEC]' in out:
                    exec_lines = [l.strip() for l in out.split('\n') if '[EXEC]' in l]
                    print(f"    [EXEC] {exec_lines}")
                
                # Check what's in the output file
                if os.path.exists(ncu_output):
                    file_size = os.path.getsize(ncu_output)
                    if file_size == 0:
                        print(f"    [DEBUG] NCU output file exists but is empty (0 bytes)")
                    else:
                        with open(ncu_output, 'r') as f:
                            preview = f.read(200)
                            print(f"    [DEBUG] NCU file size: {file_size} bytes, preview: {preview[:200]}")
                else:
                    print(f"    [DEBUG] NCU output file does not exist: {ncu_output}")
                
                if os.path.exists(ncu_output) and os.path.getsize(ncu_output) > 0:
                    ncu_results = parse_ncu_csv(ncu_output)
                    
                    if len(ncu_results) != runs_per_config:
                        print(f"    [WARNING] Expected {runs_per_config} launches, got {len(ncu_results)}")
                    
                    # Process the 4 profiled runs for this block config
                    for run_num, metrics in enumerate(ncu_results):
                        row_data = {
                            'path': path,
                            'function': function,
                            'run_id': run_num,
                            'blocks': block_config,
                            'matrix': matrix_size,
                            'ptx_path': ptx_path
                        }
                        for key, value in metrics.items():
                            if key not in ['block_size', 'grid_size']:
                                row_data[key] = value
                        
                        new_row = pd.DataFrame([row_data])
                        run_times = pd.concat([run_times, new_row], ignore_index=True)
                    
                    os.remove(ncu_output)
                else:
                    print(f"    [ERROR] NCU output missing or empty: {ncu_output}")
                    
            except Exception as e:
                print(f"    [ERROR] Block {block_idx} failed: {e}")
        
        # Save checkpoint after each matrix
        checkpoint_path = f"./results_temp/runtimes_raw_{device_id}.csv"
        run_times.to_csv(checkpoint_path, index=False)
        print(f"  [{datetime.datetime.now().strftime('%H:%M:%S')}] Matrix {matrix_idx} complete: {len(run_times)} total rows")
    
    print(f"\n[SUCCESS] Processed all {matrix_len} matrices for {function}")
    print(f"{'='*80}\n")
    return run_times




def compute_aggregated_stats(raw_data_path, output_path):
    """Compute avg, std, min, max, p99 for each kernel configuration"""
    df = pd.read_csv(raw_data_path)
    
    if len(df) == 0:
        print(f"[WARNING] No data to aggregate in {raw_data_path}")
        pd.DataFrame().to_csv(output_path, index=False)
        return
    
    # Auto-detect metric columns (numeric columns that aren't metadata)
    groupby_cols = ['path', 'function', 'blocks', 'matrix', 'ptx_path']
    metadata_cols = groupby_cols + ['run_id']
    metric_cols = [col for col in df.columns 
                   if col not in metadata_cols and pd.api.types.is_numeric_dtype(df[col])]
    
    if not metric_cols:
        print(f"[WARNING] No numeric metric columns found for aggregation")
        pd.DataFrame().to_csv(output_path, index=False)
        return
    
    print(f"[STATS] Aggregating {len(metric_cols)} metrics: {metric_cols[:10]}{'...' if len(metric_cols) > 10 else ''}")
    agg_funcs = {
        col: ['mean', 'std', 'min', 'max', lambda x: x.quantile(0.99)]
        for col in metric_cols
    }
    aggregated = df.groupby(groupby_cols).agg(agg_funcs)
    aggregated.columns = ['_'.join(col).strip() for col in aggregated.columns.values]
    aggregated = aggregated.reset_index()
    aggregated.columns = [
        col.replace('<lambda_0>', 'p99').replace('<lambda>', 'p99') 
        for col in aggregated.columns
    ]
    aggregated.to_csv(output_path, index=False)
    print(f"[STATS] Aggregated statistics saved to {output_path}")


