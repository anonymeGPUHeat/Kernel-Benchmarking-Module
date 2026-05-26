import pandas as pd
import subprocess
import time
from os import path
import sys
import datetime
import os
import platform
import signal
from common import parse_ncu_csv, compute_aggregated_stats

#global variables for MPS
MPS_PIPE_DIR = "/tmp/nvidia-mps"
MPS_LOG_DIR = "/tmp/nvidia-log"
ENEMY_PID = None
ENEMY_PROC = None  

#init MPS server
def setup_mps():
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Setting up MPS...")
    os.environ['CUDA_MPS_PIPE_DIRECTORY'] = MPS_PIPE_DIR
    os.environ['CUDA_MPS_LOG_DIRECTORY'] = MPS_LOG_DIR
    os.makedirs(MPS_PIPE_DIR, exist_ok=True)
    os.makedirs(MPS_LOG_DIR, exist_ok=True)
    try:
        start_cmd = f"echo start_server -uid $(id -u) | sudo CUDA_MPS_PIPE_DIRECTORY={MPS_PIPE_DIR} nvidia-cuda-mps-control -d"
        result = subprocess.run(start_cmd, shell=True, capture_output=True, text=True)
        
        if result.returncode != 0:
            print(f"[ERROR] MPS setup failed: {result.stderr}")
            return False
        
        time.sleep(2)  
        print(f"[SUCCESS] MPS initialized")
        return True
    except Exception as e:
        print(f"[ERROR] MPS setup exception: {e}")
        return False

def stop_mps():
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Stopping MPS...")
    try:
        stop_cmd = f"echo quit | sudo CUDA_MPS_PIPE_DIRECTORY={MPS_PIPE_DIR} nvidia-cuda-mps-control"
        subprocess.run(stop_cmd, shell=True, capture_output=True)
        subprocess.run(f"rm -rf {MPS_PIPE_DIR}", shell=True)
        subprocess.run(f"rm -rf {MPS_LOG_DIR}", shell=True)
        print(f"[SUCCESS] MPS stopped and cleaned up")
    except Exception as e:
        print(f"[WARNING] MPS cleanup error: {e}")


def launch_enemy_kernel(enemy_bin, log_path):
    """Launch enemy kernel as background process (infinite iterations) - ONCE FOR ALL KERNELS"""
    global ENEMY_PID, ENEMY_PROC
    print(f"\n{'='*80}")
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Launching INFINITE enemy kernel...")
    print(f"[INFO] Enemy will run continuously for ALL kernel profiling")
    print(f"{'='*80}\n")
    
    # 0 iterations means infinite loop
    enemy_cmd = f"{enemy_bin} 0"
    with open(log_path, 'w') as log_file:
        proc = subprocess.Popen(enemy_cmd, stdout=log_file, stderr=subprocess.STDOUT, shell=True)
        ENEMY_PID = proc.pid
        ENEMY_PROC = proc
    
    print(f"[SUCCESS] Enemy kernel launched (PID: {ENEMY_PID})")
    print(f"[INFO] Waiting 3s for enemy to saturate L2 cache...")
    time.sleep(3)
    print(f"[SUCCESS] Enemy is now saturating L2 cache\n")
    return proc

def kill_enemy_kernel():
    """Terminate the enemy kernel process - ONCE AT THE END"""
    global ENEMY_PID, ENEMY_PROC
    
    if ENEMY_PROC and ENEMY_PID:
        print(f"\n{'='*80}")
        print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Terminating enemy (PID: {ENEMY_PID})...")
        print(f"{'='*80}")
        try:
            os.kill(ENEMY_PID, signal.SIGKILL)
            ENEMY_PROC.wait(timeout=5)
            print(f"[SUCCESS] Enemy terminated")
        except Exception as e:
            print(f"[WARNING] Error killing enemy: {e}")
        finally:
            ENEMY_PID = None
            ENEMY_PROC = None
    else:
        print(f"[INFO] No enemy process to terminate")


def run_file_with_ncu(path:str, function, run_times, device_id, flags, matrix_len, ncu_metrics, 
                      ptx_path='', use_mps=False):
    """
    Run kernel with NCU profiling
    Enemy kernel (if enabled) runs continuously in background - NOT launched here
    """
    timestamp_start = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    scenario = "WITH ENEMY (MPS)" if use_mps else "ALONE"
    
    print(f"\n{'='*80}")
    print(f"[TIMESTAMP] Starting kernel: {function} [{scenario}] at {timestamp_start}")
    print(f"{'='*80}")
    
    bin_path = "./bin/"
    if platform.system() == "Windows":
        bin_file = os.path.join(bin_path, f"{device_id}.exe")
    else:
        bin_file = os.path.join(bin_path, f"{device_id}.out")
    
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Compiling...")
    compile_cmd = f"nvcc {flags} {path} -o {bin_file}"
    proc = subprocess.Popen(compile_cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE, 
                           shell=True, universal_newlines=True)
    (out, err) = proc.communicate()
    
    if proc.returncode != 0:
        print(f"[ERROR] Compilation failed at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"STDERR:\n{err}")
        new_row = pd.DataFrame([{
            'path': path, 'function': function, 'run_id': -1, 'time': -1, 'blocks': None, 'matrix': None,
            'cache_miss': None, 'cache_hit_rate': None, 'sm_cycles': None, 
            'stall_scoreboard': None, 'gpu_time': None, 'ptx_path': ptx_path, 'with_enemy': use_mps
        }])
        return pd.concat([run_times, new_row], ignore_index=True)
    
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Compilation successful")
    
    num_configs = int(matrix_len) * 20
    total_measurements = num_configs * 50
    print(f"[INFO] Configurations: {num_configs} (matrix_len={matrix_len} × 20 blocks)")
    print(f"[INFO] Total measurements: {total_measurements} (50 runs per config)")
    
    if use_mps:
        print(f"[INFO] Enemy kernel is running in background (PID: {ENEMY_PID})")
    
    suffix = "with_enemy" if use_mps else "alone"
    ncu_output = os.path.abspath(f"./results2/ncu_{device_id}_{function}_{suffix}.csv")
    
    ncu_cmd = (
        f'sudo %(which ncu) --profile-from-start off '
        f'--metrics {ncu_metrics} '
        f'--csv '
        f'--log-file "{ncu_output}" '
        f'--target-processes all '
        f'"{bin_file}" {matrix_len}'
    )
    
    try:
        print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Starting NCU profiling...")
        ncu_start_time = time.time()
        proc = subprocess.Popen(ncu_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              shell=True, universal_newlines=True)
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
                blocks = [[8,8],[16,16],[24,24],[32,32],[1,64],[1,128],[1,192],[1,256],[1,320],[1,384],
                         [1,448],[1,512],[1,576],[1,640],[1,704],[1,768],[1,832],[1,896],[1,960],[1,1024]]
                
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
                        'ptx_path': ptx_path,
                        'with_enemy': use_mps
                    }])
                    run_times = pd.concat([run_times, new_row], ignore_index=True)
                    rows_added += 1
                
                if current_config != -1:
                    matrix_idx_last = current_config // 20
                    block_idx_last = current_config % 20
                    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Config {current_config}/{num_configs-1} done: matrix={matrices[matrix_idx_last]}, blocks={blocks[block_idx_last]}")
                
                print(f"[SUCCESS] Processed {rows_added} measurements for {function} [{scenario}]")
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
        
        crash_log = f"./results2/crash_log_{device_id}_{function}_{suffix}.txt"
        with open(crash_log, 'w') as f:
            f.write(f"Crash timestamp: {timestamp_crash}\n")
            f.write(f"Function: {function}\n")
            f.write(f"Scenario: {scenario}\n")
            f.write(f"Exception: {str(e)}\n")
            f.write(traceback.format_exc())
        print(f"[INFO] Crash details saved to: {crash_log}")
    
    print(f"{'='*80}\n")
    return run_times


def main():
    print(f"\n{'='*80}")
    print(f"[TIMESTAMP] Program start: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}\n")
    
    if len(sys.argv) < 4:
        print("Usage: python script.py <device_id> <matrix_len> <flags> [enemy_kernel_path] [--use-mps]")
        sys.exit(1)
    
    device_id = int(sys.argv[1])
    matrix_len = str(sys.argv[2])
    flags = str(sys.argv[3])
    enemy_kernel_path = sys.argv[4] if len(sys.argv) > 4 else None
    use_mps = "--use-mps" in sys.argv
    
    ncu_metrics = "lts__t_sectors_lookup_miss.sum,lts__t_sector_op_read_hit_rate.pct,sm__cycles_elapsed.avg,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.pct,gpu__time_duration"
    
    data_path = "./data/"
    results_path = "./results_temp/"
    
    enemy_bin = None
    enemy_log = None
    if use_mps:
        if not enemy_kernel_path:
            print("[ERROR] --use-mps flag requires enemy kernel path as 4th argument")
            sys.exit(1)
        
        if not setup_mps():
            print("[ERROR] Failed to setup MPS. Exiting.")
            sys.exit(1)
        enemy_bin = './bin/enemy_process'  #i will hardcode it here
        enemy_log = os.path.abspath(f"./results_temp/enemy_log_{device_id}_global.txt")
        
        if not os.path.exists(enemy_bin):
            print(f"[ERROR] Enemy binary not found at: {enemy_bin}")
            print("[INFO] Please compile it first or update the path in the script")
            stop_mps()
            sys.exit(1)
        launch_enemy_kernel(enemy_bin, enemy_log)
    
    try:
        runs = pd.read_csv(data_path + 'kernel_list_with_ptx.csv')
        runs = runs.head(1) 
        print(f"[INFO] Loaded {len(runs)} kernels from kernel_list_with_ptx.csv")
        
        runtimes_path = results_path + "runtimes_raw_" + str(device_id) + ".csv"
        run_times = pd.DataFrame(columns=[
            'path', 'function', 'run_id', 'time', 'blocks', 'matrix',
            'cache_miss', 'cache_hit_rate', 'sm_cycles', 'stall_scoreboard', 'gpu_time', 'ptx_path', 'with_enemy'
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
            ptx_path = row.get('ptx_path', '')
            if not any(run_times["path"] == mainfile):
                len_before = len(run_times)
                run_times = run_file_with_ncu(mainfile, row["function"], run_times, device_id, 
                                             flags, matrix_len, ncu_metrics, ptx_path, 
                                             use_mps=use_mps)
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
        
        if len(run_times) > 0:
            stats_output = results_path + "runtimes_stats_" + str(device_id) + ".csv"
            compute_aggregated_stats(raw_output, stats_output)
        else:
            print("[WARNING] No data to aggregate!")
        
        timestamp_end = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        total_time = time.time() - total_compute_time
        print(f"\n{'='*80}")
        print(f"[TIMESTAMP] Program end: {timestamp_end}")
        print(f"[TIMING] Total execution time: {total_time:.2f}s ({total_time/60:.2f} minutes)")
        print(f"{'='*80}\n")
    
    finally:
        if use_mps:
            kill_enemy_kernel()
            stop_mps()


if __name__ == "__main__":
    main()
