import pandas as pd
import subprocess
import time
from os import path
import sys
import datetime
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from preprocess.common import (run_file_with_ncu_contention,
                                   compute_aggregated_stats, safe_save)
    from preprocess.concurrent.enemy_mgmt import start_enemy, stop_enemy
    from preprocess.concurrent.remakemain import remake_main, edit_values
    from preprocess.config import (NCU_METRICS, DATA_PATH, RESULTS_PATH,
                                   KERNEL_LIST_FILE, NUM_BLOCKS,
                                   NUM_PROFILED_RUNS, MATRIX_SIZES,
                                   ENEMY_BINARY_PATH, ENEMY_WARMUP_SLEEP,
                                   CUDA_MPS_PIPE_DIRECTORY, CUDA_MPS_LOG_DIRECTORY)
except ImportError:
    try:
        from common import (run_file_with_ncu_contention,
                            compute_aggregated_stats, safe_save,)
        from concurrent.enemy_mgmt import start_enemy, stop_enemy
        from concurrent.remakemain import remake_main, edit_values
        from config import (NCU_METRICS, DATA_PATH, RESULTS_PATH,
                            KERNEL_LIST_FILE, NUM_BLOCKS,
                            NUM_PROFILED_RUNS, MATRIX_SIZES,
                            ENEMY_BINARY_PATH, ENEMY_WARMUP_SLEEP,
                            CUDA_MPS_PIPE_DIRECTORY, CUDA_MPS_LOG_DIRECTORY)
    except ImportError as e:
        print(f"[FATAL] Could not import required modules: {e}")
        sys.exit(1)


def main():
    print(f"[TIMESTAMP] Program start: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    device_id  = int(sys.argv[1])
    matrix_len = str(sys.argv[2])
    flags      = str(sys.argv[3])

    ncu_metrics = ",".join(NCU_METRICS)
    data_path   = DATA_PATH
    results_path = RESULTS_PATH

    if not os.path.isfile(ENEMY_BINARY_PATH):
        print(f"[FATAL] Enemy binary not found: {ENEMY_BINARY_PATH}")
        print(f"        Run build_enemy.sh first, then retry.")
        sys.exit(1)


    runs = pd.read_csv(data_path + KERNEL_LIST_FILE)
    print(f"[INFO] Loaded {len(runs)} kernels from {KERNEL_LIST_FILE}")


    runtimes_path = results_path + "runtimes_raw_contention_" + str(device_id) + ".csv"

    run_times = pd.DataFrame(columns=['path', 'function', 'run_id', 'blocks', 'matrix', 'ptx_path'])

    failed_kernels        = []
    successful_kernels    = []
    partial_success_kernels = []
    raw_done_path = results_path + "runtimes_raw_contention_done_" + str(device_id) + ".csv"

    checkpoint_df = pd.DataFrame()
    done_df       = pd.DataFrame()

    if path.exists(runtimes_path):
        try:
            checkpoint_df = pd.read_csv(runtimes_path, low_memory=False)
            print(f"[INFO] Loaded contention checkpoint: {len(checkpoint_df)} rows")
        except Exception as e:
            print(f"[WARNING] Checkpoint file corrupted, ignoring: {e}")

    if path.exists(raw_done_path):
        try:
            done_df = pd.read_csv(raw_done_path, low_memory=False)
            print(f"[INFO] Loaded contention final file: {len(done_df)} rows")
        except Exception as e:
            print(f"[WARNING] Final file corrupted, ignoring: {e}")

    if len(checkpoint_df) > 0 or len(done_df) > 0:
        combined  = pd.concat([done_df, checkpoint_df], ignore_index=True)
        key_cols  = [c for c in ['path', 'function', 'run_id', 'blocks', 'matrix']
                     if c in combined.columns]
        run_times = combined.drop_duplicates(subset=key_cols, keep='last')
        print(f"[INFO] Merged contention results: {len(run_times)} rows total")
        run_times.to_csv(runtimes_path, index=False)
    else:
        print(f"[INFO] No existing contention results — starting fresh")

    print(f"\n{'='*80}")
    print(f"[ENEMY] Launching aggressor kernel (infinite mode, green context, 2 SMs)")
    print(f"[ENEMY] Binary: {ENEMY_BINARY_PATH}")
    print(f"{'='*80}\n")

    enemy_proc = None
    #print("before enemy try dfkkfjs")
    try:
        #print("afterrr enemy tryyyy jdhfjksfhj")
        enemy_proc = start_enemy(ENEMY_BINARY_PATH, ENEMY_WARMUP_SLEEP)
    except Exception as e:
        print(f"[FATAL] Could not start enemy process: {e}")
        sys.exit(1)

    total_compute_time = time.time()
    counter = 0

    try:
        for index, row in runs.iterrows():
            kernel_path = (data_path + "kernels/" +
                           str(row["Repo"]) + "/" +
                           str(row["underdirectory"]))
            mainfile    = kernel_path + "/" + "main.cu"

            if not any(run_times["path"].isin([mainfile])):
                print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] "
                      f"Generating main.cu (green ctx) for {row['function']}...")

                #remake_main(kernel_path, row['variables'], row['function'],matrix_len=int(matrix_len), use_green_context=True)

                print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Editing values...")
                #edit_values(mainfile, device_id)

                if enemy_proc.poll() is not None:
                    print(f"[WARNING] Enemy process died (rc={enemy_proc.returncode})! "
                          f"Attempting restart...")
                    try:
                        enemy_proc = start_enemy(ENEMY_BINARY_PATH, ENEMY_WARMUP_SLEEP)
                    except Exception as e:
                        print(f"[FATAL] Could not restart enemy: {e}")
                        raise

                ptx_path   = row.get('ptx_path', '')
                len_before = len(run_times)

                run_times, status = run_file_with_ncu_contention(
                    mainfile, row["function"], run_times, device_id,
                    flags, matrix_len, ncu_metrics, ptx_path,
                    enemy_proc=enemy_proc
                )

                len_after     = len(run_times)
                rows_added    = len_after - len_before
                expected_rows = int(matrix_len) * NUM_BLOCKS * NUM_PROFILED_RUNS
                print(f"[INFO] Added {rows_added} rows (expected {expected_rows})")

                if status['success']:
                    if status.get('error_type') == 'PARTIAL_DATA':
                        partial_success_kernels.append({
                            'Repo':            row['Repo'],
                            'underdirectory':  row['underdirectory'],
                            'function':        row['function'],
                            'rows_expected':   expected_rows,
                            'rows_captured':   rows_added,
                            'note':            status['error_msg']
                        })
                    else:
                        successful_kernels.append(row['function'])
                else:
                    failed_kernels.append({
                        'Repo':           row['Repo'],
                        'underdirectory': row['underdirectory'],
                        'function':       row['function'],
                        'error_type':     status['error_type'],
                        'error_message':  status['error_msg'],
                        'path':           mainfile
                    })

                safe_save(run_times, runtimes_path)
                print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] "
                      f"Saved checkpoint to {runtimes_path}")
            else:
                print(f"[SKIP] {row['function']} already in contention results")

            counter += 1

    finally:
        print(f"\n[ENEMY] Stopping aggressor kernel...")
        stop_enemy(enemy_proc)

        print(f"[MPS] Shutting down MPS control daemon...")
        mps_env = (
            f"CUDA_MPS_PIPE_DIRECTORY={CUDA_MPS_PIPE_DIRECTORY} "
            f"CUDA_MPS_LOG_DIRECTORY={CUDA_MPS_LOG_DIRECTORY}"
        )
        try:
            subprocess.run(
                f"echo quit | sudo sh -c '{mps_env} nvidia-cuda-mps-control'",
                shell=True, timeout=15
            )
            subprocess.run(
                f"sudo rm -rf {CUDA_MPS_PIPE_DIRECTORY} {CUDA_MPS_LOG_DIRECTORY}",
                shell=True, timeout=10
            )
            print(f"[MPS] Daemon stopped and pipe directories cleaned up.")
        except Exception as e:
            print(f"[MPS] Warning — clean shutdown failed (may already be stopped): {e}")

    if failed_kernels:
        failed_path = results_path + "failed_kernels_contention_" + str(device_id) + ".csv"
        pd.DataFrame(failed_kernels).to_csv(failed_path, index=False)
        print(f"[WARNING] {len(failed_kernels)} kernels failed — saved to {failed_path}")

    if partial_success_kernels:
        partial_path = results_path + "partial_success_kernels_contention_" + str(device_id) + ".csv"
        pd.DataFrame(partial_success_kernels).to_csv(partial_path, index=False)
        print(f"[WARNING] {len(partial_success_kernels)} partial — saved to {partial_path}")

    print(f"\n[INFO] Total contention results collected: {len(run_times)} rows")

    raw_output = results_path + "runtimes_raw_contention_done_" + str(device_id) + ".csv"
    if path.exists(raw_output):
        existing_final = pd.read_csv(raw_output, low_memory=False)
        combined       = pd.concat([existing_final, run_times], ignore_index=True)
        key_cols       = ['path', 'function', 'run_id', 'blocks', 'matrix']
        key_cols       = [c for c in key_cols if c in combined.columns]
        run_times      = combined.drop_duplicates(subset=key_cols, keep='last')
        print(f"[INFO] Merged with existing final file → {len(run_times)} rows after dedup")

    safe_save(run_times, raw_output)
    print(f"[INFO] Final contention raw data saved to {raw_output}")

    if len(run_times) > 0:
        stats_output = results_path + "runtimes_stats_contention_" + str(device_id) + ".csv"
        compute_aggregated_stats(raw_output, stats_output)
    else:
        print("[WARNING] No data to aggregate!")

    timestamp_end  = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    total_time     = time.time() - total_compute_time

    print(f"\n{'='*80}")
    print(f"[SUMMARY] Contention Kernel Profiling Results")
    print(f"{'='*80}")
    print(f"Total kernels processed : {len(runs)}")
    print(f"Successful              : {len(successful_kernels)}")
    print(f"Partial success         : {len(partial_success_kernels)}")
    print(f"Failed                  : {len(failed_kernels)}")

    if failed_kernels:
        error_types = {}
        for fk in failed_kernels:
            et = fk['error_type']
            error_types[et] = error_types.get(et, 0) + 1
        print(f"\nFailed kernels breakdown:")
        for et, count in sorted(error_types.items(), key=lambda x: -x[1]):
            print(f"  {et}: {count}")

    print(f"{'='*80}")
    print(f"\n[TIMESTAMP] Program end: {timestamp_end}")
    print(f"[TIMING] Total execution time: {total_time:.2f}s ({total_time/60:.2f} minutes)")


if __name__ == "__main__":
    main()
