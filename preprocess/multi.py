import pandas as pd
import time
from os import path
import sys
import datetime
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from preprocess.common import run_file_with_ncu, compute_aggregated_stats, safe_save
    from preprocess.concurrent.remakemain import remake_main, edit_values
    from preprocess.config import NCU_METRICS, DATA_PATH, RESULTS_PATH, KERNEL_LIST_FILE, NUM_BLOCKS, NUM_PROFILED_RUNS, MATRIX_SIZES
except ImportError:
    from common import run_file_with_ncu, compute_aggregated_stats, safe_save
    from concurrent.remakemain import remake_main, edit_values
    from config import NCU_METRICS, DATA_PATH, RESULTS_PATH, KERNEL_LIST_FILE, NUM_BLOCKS, NUM_PROFILED_RUNS, MATRIX_SIZES



def main():
    print(f"[TIMESTAMP] Program start: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    device_id = int(sys.argv[1])
    matrix_len = str(sys.argv[2])
    flags = str(sys.argv[3])
    ncu_metrics = NCU_METRICS
    #adding this rn
    ncu_metrics = ",".join(NCU_METRICS)
    data_path = DATA_PATH
    results_path = RESULTS_PATH
    runs = pd.read_csv(data_path + KERNEL_LIST_FILE)
    #runs = runs.head(2)  #for testing
    print(f"[INFO] Loaded {len(runs)} kernels from kernel_list.csv")
    runtimes_path = results_path + "runtimes_raw_" + str(device_id) + ".csv"
    run_times = pd.DataFrame(columns=['path', 'function', 'run_id', 'blocks', 'matrix', 'ptx_path'])
    
    # Track failed kernels
    failed_kernels = []
    successful_kernels = []
    partial_success_kernels = []
    
    raw_done_path = results_path + "runtimes_raw_done_" + str(device_id) + ".csv"
    checkpoint_df = pd.DataFrame()
    done_df = pd.DataFrame()
    if path.exists(runtimes_path):
        try:
            checkpoint_df = pd.read_csv(runtimes_path, low_memory=False)
            print(f"[INFO] Loaded checkpoint file: {len(checkpoint_df)} rows")
        except Exception as e:
            print(f"[WARNING] Checkpoint file corrupted, ignoring: {e}")
    if path.exists(raw_done_path):
        try:
            done_df = pd.read_csv(raw_done_path, low_memory=False)
            print(f"[INFO] Loaded final file: {len(done_df)} rows")
        except Exception as e:
            print(f"[WARNING] Final file corrupted, ignoring: {e}")
    if len(checkpoint_df) > 0 or len(done_df) > 0:
        combined = pd.concat([done_df, checkpoint_df], ignore_index=True)
        key_cols = [c for c in ['path', 'function', 'run_id', 'blocks', 'matrix'] if c in combined.columns]
        run_times = combined.drop_duplicates(subset=key_cols, keep='last')
        print(f"[INFO] Using merged results: {len(run_times)} rows total")
        run_times.to_csv(runtimes_path, index=False)
        print(f"[INFO] Checkpoint synced to {runtimes_path}")
    else:
        print(f"[INFO] No existing results file")
    counter = 0
    total_compute_time = time.time()
    for index, row in runs.iterrows():
        kernel_path = data_path + "kernels/" + str(row["Repo"]) + "/" + str(row["underdirectory"])
        mainfile = kernel_path + "/" + "main.cu"
        if not any(run_times["path"].isin([mainfile])):
            print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] Generating main.cu for {row['function']}...")
            #remake_main(kernel_path, row['variables'], row['function'], matrix_len=int(matrix_len),use_green_context=True)
            print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Editing values...")
            #edit_values(mainfile, device_id)
            ptx_path = row.get('ptx_path', '')
            len_before = len(run_times)
            run_times, status = run_file_with_ncu(mainfile, row["function"], run_times, device_id, flags, matrix_len, ncu_metrics,ptx_path)
            len_after = len(run_times)
            rows_added = len_after - len_before
            expected_rows = int(matrix_len)*NUM_BLOCKS*NUM_PROFILED_RUNS
            print(f"[INFO] Added {rows_added} rows (expected {expected_rows})")
            
            # Track kernel status
            if status['success']:
                if status.get('error_type') == 'PARTIAL_DATA':
                    partial_success_kernels.append({
                        'Repo': row['Repo'],
                        'underdirectory': row['underdirectory'],
                        'function': row['function'],
                        'rows_expected': expected_rows,
                        'rows_captured': rows_added,
                        'note': status['error_msg']
                    })
                else:
                    successful_kernels.append(row['function'])
            else:
                failed_kernels.append({
                    'Repo': row['Repo'],
                    'underdirectory': row['underdirectory'],
                    'function': row['function'],
                    'error_type': status['error_type'],
                    'error_message': status['error_msg'],
                    'path': mainfile
                })
            
            #run_times.to_csv(runtimes_path, index=False)
            safe_save(run_times, runtimes_path)
            print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Saved checkpoint to {runtimes_path}")
        else:
            print(f"[SKIP] {row['function']} already processed")
        counter += 1
    print(f"\n[INFO] Total results collected: {len(run_times)} rows")
    
    # Save failed kernels report
    if failed_kernels:
        failed_path = results_path + "failed_kernels_" + str(device_id) + ".csv"
        failed_df = pd.DataFrame(failed_kernels)
        failed_df.to_csv(failed_path, index=False)
        print(f"[WARNING] {len(failed_kernels)} kernels failed - details saved to {failed_path}")
    
    if partial_success_kernels:
        partial_path = results_path + "partial_success_kernels_" + str(device_id) + ".csv"
        partial_df = pd.DataFrame(partial_success_kernels)
        partial_df.to_csv(partial_path, index=False)
        print(f"[WARNING] {len(partial_success_kernels)} kernels had partial data - details saved to {partial_path}")
    
    raw_output = results_path + "runtimes_raw_done_" + str(device_id) + ".csv"
    if path.exists(raw_output):
        existing_final = pd.read_csv(raw_output, low_memory=False)
        combined = pd.concat([existing_final, run_times], ignore_index=True)
        key_cols = ['path', 'function', 'run_id', 'blocks', 'matrix']
        key_cols = [c for c in key_cols if c in combined.columns]
        run_times = combined.drop_duplicates(subset=key_cols, keep='last')
        print(f"[INFO] Merged with existing final file: {len(existing_final)} + {len(run_times)} → {len(run_times)} rows after dedup")
    #run_times.to_csv(raw_output, index=False)
    safe_save(run_times, raw_output)
    print(f"[INFO] Final raw data saved to {raw_output}")
    if len(run_times) > 0:
        stats_output = results_path + "runtimes_stats_" + str(device_id) + ".csv"
        compute_aggregated_stats(raw_output, stats_output)
    else:
        print("[WARNING] No data to aggregate!")
    timestamp_end = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    total_time = time.time() - total_compute_time
    
    print(f"\n{'='*80}")
    print(f"[SUMMARY] Kernel Profiling Results")
    print(f"{'='*80}")
    print(f"Total kernels processed: {len(runs)}")
    print(f"Successful: {len(successful_kernels)}")
    print(f"Partial success: {len(partial_success_kernels)}")
    print(f"Failed: {len(failed_kernels)}")
    if failed_kernels:
        print(f"\nFailed kernels breakdown:")
        error_types = {}
        for fk in failed_kernels:
            error_type = fk['error_type']
            error_types[error_type] = error_types.get(error_type, 0) + 1
        for error_type, count in sorted(error_types.items(), key=lambda x: -x[1]):
            print(f"  {error_type}: {count}")
    print(f"{'='*80}")
    
    print(f"\n[TIMESTAMP] Program end: {timestamp_end}")
    print(f"[TIMING] Total execution time: {total_time:.2f}s ({total_time/60:.2f} minutes)")


if __name__ == "__main__":
    main()

