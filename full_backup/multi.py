import pandas as pd
import time
from os import path
import sys
import datetime
try:
    from preprocess.common import run_file_with_ncu, compute_aggregated_stats
    from preprocess.remakemain import remake_main, edit_values
except ImportError:
    from common import run_file_with_ncu, compute_aggregated_stats
    from remakemain import remake_main, edit_values



def main():
    print(f"[TIMESTAMP] Program start: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    device_id = int(sys.argv[1])
    matrix_len = str(sys.argv[2])
    flags = str(sys.argv[3])
    ncu_metrics = "lts__t_sectors_lookup_miss.sum,lts__t_sector_op_read_hit_rate.pct,sm__cycles_elapsed.avg,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.pct,gpu__time_duration"
    data_path = "./data/"
    results_path = "./results_temp/"
    runs = pd.read_csv(data_path + 'kernel_list_with_ptx.csv')
    runs = runs.head(1)  #for testing
    print(f"[INFO] Loaded {len(runs)} kernels from kernel_list.csv")
    runtimes_path = results_path + "runtimes_raw_" + str(device_id) + ".csv"
    run_times = pd.DataFrame(columns=['path', 'function', 'run_id', 'blocks', 'matrix', 'ptx_path'])
    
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
            print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] Generating main.cu for {row['function']}...")
            remake_main(kernel_path, row['variables'], row['function'])
            print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Editing values...")
            edit_values(mainfile, device_id)
            ptx_path = row.get('ptx_path', '')
            len_before = len(run_times)
            run_times = run_file_with_ncu(mainfile, row["function"], run_times, device_id, flags, matrix_len, ncu_metrics,ptx_path)
            len_after = len(run_times)
            print(f"[INFO] Added {len_after - len_before} rows (expected {int(matrix_len)*13*15})")
            run_times.to_csv(runtimes_path, index=False)
            print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Saved checkpoint to {runtimes_path}")
        else:
            print(f"[SKIP] {row['function']} already processed")
        counter += 1
    print(f"\n[INFO] Total results collected: {len(run_times)} rows")
    
    raw_output = results_path + "runtimes_raw_done_" + str(device_id) + ".csv"
    run_times.to_csv(raw_output, index=False)
    print(f"[INFO] Final raw data saved to {raw_output}")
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

