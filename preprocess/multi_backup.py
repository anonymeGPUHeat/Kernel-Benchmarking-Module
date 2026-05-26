import pandas as pd
import subprocess
import time
from os import path
import sys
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
            if isinstance(metric_value, str):
                metric_value = metric_value.replace(',', '')
                try:
                    metric_value = float(metric_value)
                except:
                    metric_value = None
            if launch_id not in kernel_launches:
                kernel_launches[launch_id] = {
                    'block_size': row['Block Size'],
                    'grid_size': row['Grid Size'],
                    'cache_miss': None,
                    'cache_hit_rate': None,
                    'sm_cycles': None,
                    'stall_scoreboard': None,
                    'gpu_time': None
                }  
            if 'lts__t_sectors_lookup_miss' in metric_name:
                kernel_launches[launch_id]['cache_miss'] = metric_value
            elif 'lts__t_sector_op_read_hit_rate' in metric_name:
                kernel_launches[launch_id]['cache_hit_rate'] = metric_value
            elif 'sm__cycles_elapsed.avg' in metric_name:
                kernel_launches[launch_id]['sm_cycles'] = metric_value
            elif 'smsp__average_warps_issue_stalled_long_scoreboard' in metric_name:
                kernel_launches[launch_id]['stall_scoreboard'] = metric_value
            elif 'gpu__time_duration' in metric_name:
                kernel_launches[launch_id]['gpu_time'] = metric_value
        results = [kernel_launches[i] for i in sorted(kernel_launches.keys())] 
        return results  
    except Exception as e:
        print(f"[ERROR PARSE] Failed to parse NCU CSV: {e}")
        import traceback
        traceback.print_exc()
        return []


def run_file_with_ncu(path:str, function, run_times, device_id, flags, matrix_len, ncu_metrics,ptx_path=''):
    timestamp_start = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"\n{'='*80}")
    print(f"[TIMESTAMP] Starting kernel: {function} at {timestamp_start}")
    print(f"{'='*80}")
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
        new_row = pd.DataFrame([{
            'path': path, 'function': function, 'run_id': -1, 'time': -1, 'blocks': None, 'matrix': None,
            'cache_miss': None, 'cache_hit_rate': None, 'sm_cycles': None, 
            'stall_scoreboard': None, 'gpu_time': None, 'ptx_path': ptx_path
        }])
        return pd.concat([run_times, new_row], ignore_index=True)
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Compilation successful")
    num_configs = int(matrix_len) * 20
    total_measurements = num_configs * 50
    print(f"[INFO] Configurations: {num_configs} (matrix_len={matrix_len} × 20 blocks)")
    print(f"[INFO] Total measurements: {total_measurements} (50 runs per config)")
    ncu_output = os.path.abspath(f"./results2/ncu_temp_{device_id}_{function}.csv")
    ncu_cmd = (
        f'ncu --profile-from-start off '
        f'--metrics {ncu_metrics} '
        f'--csv '
        f'--log-file "{ncu_output}" '
        f'--target-processes all '
        f'"{bin_file}" {matrix_len}'
    )
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Starting NCU profiling (NO TIMEOUT)...")
    try:
        ncu_start_time = time.time()
        proc = subprocess.Popen(ncu_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,shell=True, universal_newlines=True)
        (out, err) = proc.communicate()
        ncu_elapsed = time.time() - ncu_start_time
        timestamp_end = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] NCU completed")
        print(f"[TIMESTAMP] NCU finished at {timestamp_end}")
        print(f"[TIMING] NCU took {ncu_elapsed:.2f}s ({ncu_elapsed/60:.2f} minutes)")
        print(f"[INFO] NCU return code: {proc.returncode}")
        if os.path.exists(ncu_output):
            file_size = os.path.getsize(ncu_output)
            print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] NCU output file: {file_size} bytes")
            if file_size > 0:
                print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Parsing NCU results...")
                ncu_results = parse_ncu_csv(ncu_output)
                print(f"[INFO] Parsed {len(ncu_results)} measurements (expected {total_measurements})")
                if len(ncu_results) == 0:
                    print(f"[WARNING] No results parsed from NCU output")
                    print(f"[INFO] NCU file kept at: {ncu_output}")
                    return run_times
                matrices = [[240,240],[496,496],[784,784],[1016,1016],[1232,1232],[1680,1680],[2024,2024]]
                blocks = [[8,8],[16,16],[24,24],[32,32],[1,64],[1,128],[1,192],[1,256],[1,320],[1,384],[1,448],[1,512],[1,576],[1,640],[1,704],[1,768],[1,832],[1,896],[1,960],[1,1024]]
                print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Processing and saving results...")    
                current_config = -1
                rows_added = 0   
                for idx, metrics in enumerate(ncu_results):
                    config_num = idx // 50
                    run_num = idx % 50
                    if config_num != current_config:
                        if current_config != -1:
                            matrix_idx_prev = current_config // 20
                            block_idx_prev = current_config % 20
                            print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Config {current_config}/{num_configs-1} done: matrix={matrices[matrix_idx_prev]}, blocks={blocks[block_idx_prev]}")
                        current_config = config_num 
                    matrix_idx = config_num // 20
                    block_idx = config_num % 20 
                    if matrix_idx >= int(matrix_len):
                        break
                    matrix_size = tuple(matrices[matrix_idx])
                    block_size = tuple(blocks[block_idx])
                    new_row = pd.DataFrame([{
                        'path': path,
                        'function': function,
                        'run_id': run_num,
                        'time': metrics.get('gpu_time'),
                        'blocks': block_size,
                        'matrix': matrix_size,
                        'cache_miss': metrics.get('cache_miss'),
                        'cache_hit_rate': metrics.get('cache_hit_rate'),
                        'sm_cycles': metrics.get('sm_cycles'),
                        'stall_scoreboard': metrics.get('stall_scoreboard'),
                        'gpu_time': metrics.get('gpu_time'),
                        'ptx_path': ptx_path
                    }])
                    run_times = pd.concat([run_times, new_row], ignore_index=True)
                    rows_added += 1
                if current_config != -1:
                    matrix_idx_last = current_config // 20
                    block_idx_last = current_config % 20
                    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Config {current_config}/{num_configs-1} done: matrix={matrices[matrix_idx_last]}, blocks={blocks[block_idx_last]}")
                print(f"[SUCCESS] Processed {rows_added} measurements for {function}")
                print(f"[INFO] NCU output kept at: {ncu_output}")
                
            else:
                print(f"[ERROR] NCU output file is empty (0 bytes)")
        else:
            print(f"[ERROR] NCU output file does NOT exist: {ncu_output}") 
    except Exception as e:
        timestamp_crash = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print(f"[CRASH] Exception at {timestamp_crash}: {e}")
        import traceback
        traceback.print_exc()
        crash_log = f"./results2/crash_log_{device_id}_{function}.txt"
        with open(crash_log, 'w') as f:
            f.write(f"Crash timestamp: {timestamp_crash}\n")
            f.write(f"Function: {function}\n")
            f.write(f"Exception: {str(e)}\n")
            f.write(traceback.format_exc())
        print(f"[INFO] Crash details saved to: {crash_log}")
    print(f"{'='*80}\n")
    return run_times


def compute_aggregated_stats(raw_data_path, output_path):
    """Compute avg, std, min, max, p99 for each kernel configuration"""
    df = pd.read_csv(raw_data_path)
    #metrics to aggregate
    metric_cols = ['time', 'cache_miss', 'cache_hit_rate', 'sm_cycles', 'stall_scoreboard', 'gpu_time']
    # group by kernel configuration
    groupby_cols = ['path', 'function', 'blocks', 'matrix','ptx_path']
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


def main():
    print(f"\n{'='*80}")
    print(f"[TIMESTAMP] Program start: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}\n")
    device_id = int(sys.argv[1])
    matrix_len = str(sys.argv[2])
    flags = str(sys.argv[3])
    ncu_metrics = "lts__t_sectors_lookup_miss.sum,lts__t_sector_op_read_hit_rate.pct,sm__cycles_elapsed.avg,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.pct,gpu__time_duration"
    data_path = "./data/"
    results_path = "./results4/"
    runs = pd.read_csv(data_path + 'kernel_list_with_ptx.csv')
    runs = runs.head(3)  # Testing
    print(f"[INFO] Loaded {len(runs)} kernels from kernel_list.csv")
    runtimes_path = results_path + "runtimes_raw_" + str(device_id) + ".csv"
    run_times = pd.DataFrame(columns=[
        'path', 'function', 'run_id', 'time', 'blocks', 'matrix',
        'cache_miss', 'cache_hit_rate', 'sm_cycles', 'stall_scoreboard', 'gpu_time','ptx_path'
    ])
    if path.exists(runtimes_path):
        run_times = pd.read_csv(runtimes_path, low_memory=False)
        print(f"[INFO] Loaded existing results: {len(run_times)} rows")
    else:
        print(f"[INFO] No existing results file")
    counter = 0
    total_compute_time = time.time()
    for index, row in runs.iterrows():
        kernel_path = data_path + "kernels/" + str(row["Repo"]) + "/" + str(row["underdirectory"])
        mainfile = kernel_path + "/" + "main.cu"
        if not any(run_times["path"].isin([mainfile])):
            #print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] Generating main.cu for {row['function']}...")
            #remake_main(kernel_path, row['variables'], row['function'])
            #print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Editing values...")
            #edit_values(mainfile, device_id)
            ptx_path = row.get('ptx_path', '')
            len_before = len(run_times)
            run_times = run_file_with_ncu(mainfile, row["function"], run_times, device_id, flags, matrix_len, ncu_metrics,ptx_path)
            len_after = len(run_times)
            print(f"[INFO] Added {len_after - len_before} rows (expected {int(matrix_len)*20*50})")
            run_times.to_csv(runtimes_path, index=False)
            print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Saved checkpoint to {runtimes_path}")
        else:
            print(f"[SKIP] {row['function']} already processed")
        counter += 1
    print(f"\n[INFO] Total results collected: {len(run_times)} rows")
    raw_output = results_path + "runtimes_raw_done_" + str(device_id) + ".csv"
    run_times.dropna(subset=['gpu_time']).to_csv(raw_output, index=False)
    print(f"[INFO] Final raw data saved to {raw_output}")
    # compute aggregated statistics
    if len(run_times) > 0:
        stats_output = results_path + "runtimes_stats_" + str(device_id) + ".csv"
        compute_aggregated_stats(raw_output, stats_output)
    else:
        print("[WARNING] No data to aggregate!")
    timestamp_end = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    total_time = time.time() - total_compute_time
    print(f"\n[TIMESTAMP] Program end: {timestamp_end}")
    print(f"\n[TIMING] Total execution time: {total_time:.2f}s ({total_time/60:.2f} minutes)")


if __name__ == "__main__":
    main()
