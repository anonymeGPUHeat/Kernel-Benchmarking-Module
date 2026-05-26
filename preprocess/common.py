import pandas as pd
import subprocess
import time
import datetime
import os
import platform
import signal
try:
    from preprocess.config import (NUM_WARMUP_RUNS, NUM_PROFILED_RUNS, MATRIX_SIZES, BLOCK_CONFIGS, NUM_BLOCKS, ENEMY_BINARY_PATH, ENEMY_WARMUP_SLEEP,
                                   CUDA_MPS_PIPE_DIRECTORY, CUDA_MPS_LOG_DIRECTORY)
except ImportError:
    from config import (NUM_WARMUP_RUNS, NUM_PROFILED_RUNS, MATRIX_SIZES, BLOCK_CONFIGS, NUM_BLOCKS, ENEMY_BINARY_PATH, ENEMY_WARMUP_SLEEP,
                                   CUDA_MPS_PIPE_DIRECTORY, CUDA_MPS_LOG_DIRECTORY)

def safe_save(df, path):
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)  


def kill_gpu_processes(bin_name):
    for proc_name in [bin_name, 'ncu']:
        try:
            result = subprocess.run(f"sudo pkill -9 -f '{proc_name}'",
                shell=True, capture_output=True, timeout=10)
            if result.returncode == 0:
                print(f"  [CLEANUP] Killed lingering {proc_name} processes")
        except Exception:
            pass
    time.sleep(2)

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
                kernel_launches[launch_id] = {'block_size': row['Block Size'],'grid_size': row['Grid Size']}
            #store metric with its actual name
            kernel_launches[launch_id][metric_name] = metric_value
        results = [kernel_launches[i] for i in sorted(kernel_launches.keys())]
        return results
    except Exception as e:
        print(f"[ERROR PARSE] Failed to parse NCU CSV: {e}")
        import traceback
        traceback.print_exc()
        return []



def _compile_kernel(path, bin_file, flags, extra_flags=""):
    compile_cmd = f"nvcc {flags} {extra_flags} {path} -o {bin_file}"
    print(f"  [DEBUG] Compile cmd: {compile_cmd[:200]}")
    proc = subprocess.Popen(compile_cmd,stderr=subprocess.PIPE, stdout=subprocess.PIPE,shell=True, universal_newlines=True)
    out, err = proc.communicate()
    if proc.returncode != 0:
        error_lines = [l for l in err.split('\n') if 'error:' in l.lower()]
        first_error = error_lines[0][:200] if error_lines else err[:200]
        return False, first_error
    if err and err.strip():
        warnings = [l for l in err.split('\n')
                    if 'warning' in l.lower() or 'error' in l.lower()]
        if warnings:
            print(f"  [COMPILE WARNINGS] {len(warnings)} warning(s):")
            for w in warnings[:5]:
                print(f"    {w}")
    return True, None


def _profile_matrices(path, function, run_times, device_id, flags, matrix_len,ncu_metrics, ptx_path, extra_compile_flags=""):
    timestamp_start = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"[TIMESTAMP] Starting kernel: {function} at {timestamp_start}\n")
    status = {'success': False, 'error_type': None, 'error_msg': None, 'rows_added': 0}
    bin_path = "./bin/"
    bin_file = os.path.join(bin_path,f"{device_id}.exe" if platform.system() == "Windows" else f"{device_id}.out")
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Compiling...")
    ok, err_msg = _compile_kernel(path, bin_file, flags, extra_compile_flags)
    if not ok:
        print(f"[ERROR] Compilation failed:\n{err_msg}")
        error_row = {'path': path, 'function': function, 'run_id': -1,'blocks': None, 'matrix': None, 'ptx_path': ptx_path}
        status['error_type'] = 'COMPILATION_ERROR'
        status['error_msg']  = err_msg
        return pd.concat([run_times, pd.DataFrame([error_row])], ignore_index=True), status
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Compilation successful")
 
    matrices  = MATRIX_SIZES
    blocks  = BLOCK_CONFIGS
    num_blocks = NUM_BLOCKS
    num_matrices = int(matrix_len)
    runs_per_config = NUM_PROFILED_RUNS
    len_before   = len(run_times)
    bin_name= os.path.basename(bin_file)
    skip_remaining = False
 
    for matrix_idx in range(num_matrices):
        if skip_remaining:
            print(f"\n[SKIP] Skipping matrix {matrix_idx+1}/{num_matrices} — kernel too slow")
            continue
        matrix_size = tuple(matrices[matrix_idx])
        print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] "
              f"Profiling matrix {matrix_idx+1}/{num_matrices}: {matrix_size}")
        ncu_output = os.path.abspath(f"./results_temp/ncu_temp_{device_id}_{function}_m{matrix_idx}.csv")
        ncu_cmd = (f'sudo -n $(which ncu) '
            f'--metrics {ncu_metrics} '
            f'--profile-from-start off '
            f'--csv '
            f'--log-file "{ncu_output}" '
            f'"{bin_file}" {matrix_idx} {matrix_idx+1}')
        print(f"  [DEBUG] NCU command: {ncu_cmd[:200]}...")
 
        try:
            ncu_start_time = time.time()
            proc = subprocess.Popen(ncu_cmd,stdout=subprocess.PIPE, stderr=subprocess.PIPE,shell=True, universal_newlines=True,preexec_fn=os.setpgrp)
            timeout_seconds = 4000
            try:
                out, err = proc.communicate(timeout=timeout_seconds)
                ncu_elapsed = time.time() - ncu_start_time
                print(f"  [{datetime.datetime.now().strftime('%H:%M:%S')}] "
                      f"NCU complete in {ncu_elapsed:.1f}s")
            except subprocess.TimeoutExpired:
                print(f"  [TIMEOUT] Matrix {matrix_idx} exceeded {timeout_seconds}s — killing...")
                kill_gpu_processes(bin_name)
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    out, err = proc.communicate(timeout=10)
                except Exception:
                    out, err = '', ''
                ncu_elapsed = time.time() - ncu_start_time
 
                partial_recovered = 0
                if os.path.exists(ncu_output) and os.path.getsize(ncu_output) > 0:
                    print(f"  [TIMEOUT-RECOVERY] Parsing partial output "
                          f"({os.path.getsize(ncu_output)} bytes)...")
                    ncu_results = parse_ncu_csv(ncu_output)
                    expected_launches = num_blocks * runs_per_config
                    if ncu_results:
                        print(f"  [TIMEOUT-RECOVERY] Recovered {len(ncu_results)}/{expected_launches}")
                        launch_idx = 0
                        for block_idx in range(num_blocks):
                            block_config = tuple(blocks[block_idx])
                            for run_num in range(runs_per_config):
                                if launch_idx >= len(ncu_results):
                                    break
                                metrics = ncu_results[launch_idx]
                                launch_idx += 1
                                row_data = {'path': path, 'function': function,'run_id': run_num, 'blocks': block_config,'matrix': matrix_size, 'ptx_path': ptx_path}
                                for key, value in metrics.items():
                                    if key not in ['block_size', 'grid_size']:
                                        row_data[key] = value
                                run_times = pd.concat([run_times, pd.DataFrame([row_data])],ignore_index=True)
                                partial_recovered += 1
                            if launch_idx >= len(ncu_results):
                                break
                        if partial_recovered == expected_launches:
                            print(f"  [TIMEOUT-RECOVERY] All {partial_recovered} rows recovered")
                            status['success']    = True
                            status['error_type'] = None
                            status['error_msg']  = None
                        else:
                            status['error_type'] = 'PARTIAL_DATA'
                            status['error_msg']  = (f'Timeout after {timeout_seconds}s, recovered '
                                f'{partial_recovered}/{expected_launches} rows for matrix {matrix_size}')
                            status['success'] = True
                            if partial_recovered > 0:
                                avg_time_per_launch = ncu_elapsed / partial_recovered
                                if avg_time_per_launch > 10:
                                    print(f"  [SLOW KERNEL] ~{avg_time_per_launch:.1f}s/launch "
                                          f"— skipping remaining matrices")
                                    skip_remaining = True
                    try:
                        os.remove(ncu_output)
                    except Exception:
                        pass
 
                if partial_recovered == 0:
                    err_hint = ''
                    if err:
                        err_hint = '; '.join([l.strip() for l in err.split('\n') if l.strip() and not l.startswith('==PROF==')][:2])
                    status['error_type'] = 'TIMEOUT_NO_LAUNCH'
                    status['error_msg']  = (f'NCU timed out after {timeout_seconds}s with zero launches for matrix {matrix_size}'
                        + (f' | stderr: {err_hint[:200]}' if err_hint else ''))
                    error_row = {'path': path, 'function': function, 'run_id': -1,'blocks': None, 'matrix': matrix_size,'ptx_path': ptx_path, 'error': 'TIMEOUT_NO_LAUNCH'}
                    run_times = pd.concat([run_times, pd.DataFrame([error_row])], ignore_index=True)
                    print(f"  [TIMEOUT] Zero launches recovered; not marking kernel slow. Continuing to next matrix.")
                    if err_hint:
                        print(f"  [TIMEOUT STDERR] {err_hint[:500]}")
 
                checkpoint_path = f"./results_temp/runtimes_raw_{device_id}.csv"
                safe_save(run_times, checkpoint_path)
                print(f"  [CHECKPOINT] Saved after timeout: {len(run_times)} rows")
                continue
            if proc.returncode != 0:
                print(f"  [NCU ERROR] Return code: {proc.returncode}")
                for line in err.split('\n'):
                    if line.strip() and not line.startswith('==PROF=='):
                        print(f"    {line}")
 
            if ncu_elapsed < 10:
                print(f"  [DEBUG] Fast completion ({ncu_elapsed:.1f}s)")
                if out:
                    print(f"  [STDOUT] {out[:1000]}")
                if err:
                    err_clean = '\n'.join(l for l in err.split('\n')
                        if l.strip() and not l.startswith('==PROF=='))
                    if err_clean:
                        print(f"  [STDERR] {err_clean[:1000]}")
 
            if os.path.exists(ncu_output) and os.path.getsize(ncu_output) > 0:
                ncu_results = parse_ncu_csv(ncu_output)
                expected_launches = num_blocks * runs_per_config
                print(f"  [INFO] Parsed {len(ncu_results)} launches (expected {expected_launches})")
                if len(ncu_results) != expected_launches:
                    print(f"  [WARNING] Missing {expected_launches - len(ncu_results)} launches")
                launch_idx = 0
                for block_idx in range(num_blocks):
                    block_config = tuple(blocks[block_idx])
                    for run_num in range(
                            min(runs_per_config, len(ncu_results) - launch_idx)):
                        metrics = ncu_results[launch_idx]
                        launch_idx += 1
                        row_data = {'path': path, 'function': function,'run_id': run_num, 'blocks': block_config, 'matrix': matrix_size, 'ptx_path': ptx_path}
                        for key, value in metrics.items():
                            if key not in ['block_size', 'grid_size']:
                                row_data[key] = value
                        run_times = pd.concat([run_times, pd.DataFrame([row_data])], ignore_index=True)
                os.remove(ncu_output)
            else:
                file_exists = os.path.exists(ncu_output)
                file_size = os.path.getsize(ncu_output) if file_exists else 0
                print(f"  [ERROR] NCU output unavailable: exists={file_exists}, size={file_size}")
 
        except Exception as e:
            print(f"  [ERROR] Matrix {matrix_idx} profiling failed: {e}")
            import traceback
            traceback.print_exc()
 
        checkpoint_path = f"./results_temp/runtimes_raw_{device_id}.csv"
        safe_save(run_times, checkpoint_path)
        print(f"  [{datetime.datetime.now().strftime('%H:%M:%S')}] "
              f"Checkpoint: {len(run_times)} rows")
    rows_added = len(run_times) - len_before
    expected_rows = num_matrices * num_blocks * runs_per_config
 
    if rows_added == expected_rows and rows_added > 0:
        status['success'] = True
        status['rows_added'] = rows_added
    elif rows_added == 0:
        status['error_type'] = 'NO_PROFILING_DATA'
        status['error_msg']  = 'NCU did not capture any kernel launches (likely CUDA runtime error)'
    elif rows_added < expected_rows:
        status['success'] = True
        status['error_type'] = 'PARTIAL_DATA'
        status['error_msg']  = f'Expected {expected_rows} rows, got {rows_added}'
        status['rows_added'] = rows_added
    print(f"\n[SUCCESS] Processed {function}: "
          f"{num_matrices} matrices × {num_blocks} blocks × {runs_per_config} runs "
          f"= {len(run_times)} total rows")
    print(f"{'='*80}\n")
    return run_times, status




def run_file_with_ncu(path:str, function, run_times, device_id, flags, matrix_len, ncu_metrics,ptx_path=''):
    """Returns tuple: (run_times DataFrame, status dict)
    Status dict contains: {'success': bool, 'error_type': str, 'error_msg': str, 'rows_added': int}
    """
    timestamp_start = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"[TIMESTAMP] Starting kernel: {function} at {timestamp_start}\n")
    status = {'success': False, 'error_type': None, 'error_msg': None, 'rows_added': 0}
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
        error_lines = [l for l in err.split('\n') if 'error:' in l.lower()]
        first_error = error_lines[0][:200] if error_lines else err[:200]
        status['error_type'] = 'COMPILATION_ERROR'
        status['error_msg'] = first_error
        return pd.concat([run_times, new_row], ignore_index=True), status

    if err and err.strip():
        warnings = [l for l in err.split('\n') if 'warning' in l.lower() or 'error' in l.lower()]
        if warnings:
            print(f"[COMPILE WARNINGS] {len(warnings)} warnings/errors:")
            for w in warnings[:5]:
                print(f"  {w}")

    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Compilation successful")

    matrices = MATRIX_SIZES
    blocks = BLOCK_CONFIGS
    num_blocks = NUM_BLOCKS
    num_matrices = int(matrix_len)
    runs_per_config = NUM_PROFILED_RUNS
    len_before = len(run_times)
    bin_name = os.path.basename(bin_file)
    skip_remaining_matrices = False  # Set True if kernel is detected as pathologically slow
    for matrix_idx in range(num_matrices):
        if skip_remaining_matrices:
            print(f"\n[SKIP] Skipping matrix {matrix_idx+1}/{num_matrices} — kernel too slow")
            continue
        matrix_size = tuple(matrices[matrix_idx])
        print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] Profiling matrix {matrix_idx+1}/{num_matrices}: {matrix_size}")
        ncu_output = os.path.abspath(f"./results_temp/ncu_temp_{device_id}_{function}_m{matrix_idx}.csv")
        # NCU: profile one matrix at a time (13 blocks × 15 runs = 195 launches)
        ncu_cmd = (f'sudo -n $(which ncu) '
            f'--metrics {ncu_metrics} '
            f'--profile-from-start off '
            f'--csv '
            f'--log-file "{ncu_output}" '
            f'"{bin_file}" {matrix_idx} {matrix_idx+1}'  # matrix_start matrix_end
            )
        print(f"  [DEBUG] NCU command: {ncu_cmd[:200]}...")

        try:
            ncu_start_time = time.time()
            # Start process in new process group for proper timeout handling
            proc = subprocess.Popen(ncu_cmd,  stdout=subprocess.PIPE,  stderr=subprocess.PIPE,  shell=True,  universal_newlines=True,preexec_fn=os.setpgrp   )
            #use communicate with timeout instead of relying on shell timeout
            timeout_seconds = 4000
            try:
                (out, err) = proc.communicate(timeout=timeout_seconds)
                ncu_elapsed = time.time() - ncu_start_time
                print(f"  [{datetime.datetime.now().strftime('%H:%M:%S')}] NCU complete in {ncu_elapsed:.1f}s")
            except subprocess.TimeoutExpired:
                print(f"  [TIMEOUT] Matrix {matrix_idx} exceeded {timeout_seconds}s - killing process tree...")
                
                # Must use sudo kill because ncu and the binary run as root
                # os.killpg() cannot kill root processes from a non-root parent
                kill_gpu_processes(bin_name)
                # Also kill the shell wrapper process
                try:
                    proc.kill()
                except Exception:
                    pass
                
                try:
                    (out, err) = proc.communicate(timeout=10)
                except:
                    out, err = '', ''
                
                ncu_elapsed = time.time() - ncu_start_time
                
                partial_recovered = 0
                if os.path.exists(ncu_output) and os.path.getsize(ncu_output) > 0:
                    print(f"  [TIMEOUT-RECOVERY] NCU output file exists ({os.path.getsize(ncu_output)} bytes), parsing...")
                    ncu_results = parse_ncu_csv(ncu_output)
                    expected_launches = num_blocks * runs_per_config
                    if ncu_results:
                        print(f"  [TIMEOUT-RECOVERY] Recovered {len(ncu_results)}/{expected_launches} launches")
                        launch_idx = 0
                        for block_idx in range(num_blocks):
                            block_config = tuple(blocks[block_idx])
                            for run_num in range(runs_per_config):
                                if launch_idx >= len(ncu_results):
                                    break
                                metrics = ncu_results[launch_idx]
                                launch_idx += 1
                                row_data = {'path': path,'function': function,'run_id': run_num,'blocks': block_config,'matrix': matrix_size,'ptx_path': ptx_path }
                                for key, value in metrics.items():
                                    if key not in ['block_size', 'grid_size']:
                                        row_data[key] = value
                                run_times = pd.concat([run_times, pd.DataFrame([row_data])], ignore_index=True)
                                partial_recovered += 1
                            if launch_idx >= len(ncu_results):
                                break
                        if partial_recovered == expected_launches:
                            print(f"  [TIMEOUT-RECOVERY] ALL {partial_recovered} rows recovered — process was just slow to exit")
                            status['success'] = True
                            status['error_type'] = None
                            status['error_msg'] = None
                        else:
                            print(f"  [TIMEOUT-RECOVERY] Partial: {partial_recovered}/{expected_launches} rows recovered")
                            status['error_type'] = 'PARTIAL_DATA'
                            status['error_msg'] = f'Timeout after {timeout_seconds}s, recovered {partial_recovered}/{expected_launches} rows for matrix {matrix_size}'
                            status['success'] = True
                            # Detect pathologically slow kernels and skip remaining matrices
                            if partial_recovered > 0:
                                avg_time_per_launch = ncu_elapsed / partial_recovered
                                if avg_time_per_launch > 10:  # >10s per launch
                                    print(f"  [SLOW KERNEL] ~{avg_time_per_launch:.1f}s/launch — skipping remaining matrices")
                                    skip_remaining_matrices = True
                    try:
                        os.remove(ncu_output)
                    except:
                        pass
                if partial_recovered == 0:
                    err_hint = ''
                    if err:
                        err_hint = '; '.join([l.strip() for l in err.split('\n') if l.strip() and not l.startswith('==PROF==')][:2])
                    status['error_type'] = 'TIMEOUT_NO_LAUNCH'
                    status['error_msg'] = (f'NCU timed out after {timeout_seconds}s with zero launches for matrix {matrix_size}'
                        + (f' | stderr: {err_hint[:200]}' if err_hint else ''))
                    error_row = {'path': path, 'function': function,'run_id': -1,'blocks': None,'matrix': matrix_size,'ptx_path': ptx_path,'error': 'TIMEOUT_NO_LAUNCH' }
                    run_times = pd.concat([run_times, pd.DataFrame([error_row])], ignore_index=True)
                    print(f"  [TIMEOUT] Zero launches recovered; not marking kernel slow. Continuing to next matrix.")
                    if err_hint:
                        print(f"  [TIMEOUT STDERR] {err_hint[:500]}")
                checkpoint_path = f"./results_temp/runtimes_raw_{device_id}.csv"
                #run_times.to_csv(checkpoint_path, index=False)
                safe_save(run_times, checkpoint_path)
                print(f"  [CHECKPOINT] Saved after timeout: {len(run_times)} total rows")
                continue

            if proc.returncode != 0:
                print(f"  [NCU ERROR] Return code: {proc.returncode}")
                if err:
                    stderr_lines = err.split('\n')
                    print(f"  [NCU STDERR] ({len(stderr_lines)} lines):")
                    for line in stderr_lines:
                        if line.strip() and not line.startswith('==PROF=='):
                            print(f"    {line}")
                if out:
                    stdout_lines = out.split('\n')
                    relevant_lines = [l for l in stdout_lines if l.strip() and not l.startswith('==PROF==')]
                    if relevant_lines:
                        print(f"  [NCU STDOUT] ({len(relevant_lines)} lines):")
                        for line in relevant_lines[:20]:  
                            print(f"    {line}")
            if ncu_elapsed < 10:
                print(f"  [DEBUG] Fast completion detected ({ncu_elapsed:.1f}s)")
                if out:
                    print(f"  [STDOUT] {out[:1000]}")
                if err:
                    err_clean = '\n'.join([l for l in err.split('\n') if l.strip() and not l.startswith('==PROF==')])
                    if err_clean:
                        print(f"  [STDERR] {err_clean[:1000]}")

            if os.path.exists(ncu_output) and os.path.getsize(ncu_output) > 0:
                ncu_results = parse_ncu_csv(ncu_output)
                expected_launches = num_blocks * runs_per_config  # 13 × 15 = 195
                print(f"  [INFO] Parsed {len(ncu_results)} launches (expected {expected_launches})")
                if len(ncu_results) != expected_launches:
                    print(f"  [WARNING] Expected {expected_launches} launches, got {len(ncu_results)}")
                    print(f"  [DIAGNOSTIC] Missing {expected_launches - len(ncu_results)} launches")
                    print(f"  [DIAGNOSTIC] Return code was: {proc.returncode}")
                    if proc.returncode != 0:
                        print(f"  [DIAGNOSTIC] Previous NCU error output should be printed above")
                    print(f"  [DIAGNOSTIC] Likely reasons: GPU out of memory, power limit, or profiling session ended early")
                launch_idx = 0
                for block_idx in range(num_blocks):
                    block_config = tuple(blocks[block_idx])
                    for run_num in range(min(runs_per_config, len(ncu_results) - launch_idx)):
                        metrics = ncu_results[launch_idx]
                        launch_idx += 1
                        row_data = {'path': path,'function': function,'run_id': run_num,'blocks': block_config,'matrix': matrix_size,'ptx_path': ptx_path}
                        for key, value in metrics.items():
                            if key not in ['block_size', 'grid_size']:
                                row_data[key] = value
                        new_row = pd.DataFrame([row_data])
                        run_times = pd.concat([run_times, new_row], ignore_index=True)

                os.remove(ncu_output)
            else:
                file_exists = os.path.exists(ncu_output)
                file_size = os.path.getsize(ncu_output) if file_exists else 0
                print(f"  [ERROR] NCU output unavailable: exists={file_exists}, size={file_size} bytes")

        except Exception as e:
            print(f"  [ERROR] Matrix {matrix_idx} profiling failed: {e}")
            import traceback
            traceback.print_exc()
        checkpoint_path = f"./results_temp/runtimes_raw_{device_id}.csv"
        #run_times.to_csv(checkpoint_path, index=False)
        safe_save(run_times, checkpoint_path)
        print(f"  [{datetime.datetime.now().strftime('%H:%M:%S')}] Checkpoint: {len(run_times)} total rows")

    rows_added = len(run_times) - len_before if 'len_before' in locals() else 0
    expected_rows = num_matrices * num_blocks * runs_per_config

    if rows_added == expected_rows and rows_added > 0:
        status['success'] = True
        status['rows_added'] = rows_added
    elif rows_added == 0:
        status['error_type'] = 'NO_PROFILING_DATA'
        status['error_msg'] = 'NCU did not capture any kernel launches (likely CUDA runtime error)'
    elif rows_added < expected_rows:
        status['success'] = True  # Partial success
        status['error_type'] = 'PARTIAL_DATA'
        status['error_msg'] = f'Expected {expected_rows} rows, got {rows_added}'
        status['rows_added'] = rows_added

    print(f"\n[SUCCESS] Processed {function}: {num_matrices} matrices × {num_blocks} blocks × {runs_per_config} runs = {len(run_times)} total rows")
    print(f"{'='*80}\n")
    return run_times, status


'''
def run_file_with_ncu(path: str, function, run_times, device_id, flags, matrix_len, ncu_metrics, ptx_path=''):
    return _profile_matrices(path, function, run_times, device_id, flags,matrix_len, ncu_metrics, ptx_path,extra_compile_flags="")
 
'''



def run_file_with_ncu_contention(path: str, function, run_times, device_id,flags, matrix_len, ncu_metrics, ptx_path='',enemy_proc=None):
    if enemy_proc is not None and enemy_proc.poll() is not None:
        print("[WARNING] Enemy process has already exited before profiling started! "
              "Contention results may be unreliable.")
    return _profile_matrices(path, function, run_times, device_id, flags,matrix_len, ncu_metrics, ptx_path,extra_compile_flags="-lcuda")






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
    agg_funcs = {col: ['mean', 'std', 'min', 'max', lambda x: x.quantile(0.99)] for col in metric_cols}
    aggregated = df.groupby(groupby_cols).agg(agg_funcs)
    aggregated.columns = ['_'.join(col).strip() for col in aggregated.columns.values]
    aggregated = aggregated.reset_index()
    aggregated.columns = [col.replace('<lambda_0>', 'p99').replace('<lambda>', 'p99') for col in aggregated.columns ]
    aggregated.to_csv(output_path, index=False)
    print(f"[STATS] Aggregated statistics saved to {output_path}")
