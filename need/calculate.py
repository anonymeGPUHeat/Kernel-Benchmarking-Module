import pandas as pd

df = pd.read_csv('CONTENTION_RESULTS.csv')

# Each kernel is uniquely identified by its path + function name
kernel_id_cols = ['path', 'function']

# Count unique (path, function) combinations
unique_kernels = df[kernel_id_cols].drop_duplicates()
n_unique_kernels = len(unique_kernels)

# Verify: count configs per kernel (should be consistent)
configs_per_kernel = df.groupby(kernel_id_cols)['blocks'].nunique()
#runs_per_config = df.groupby(kernel_id_cols + ['blocks'])['run_id'].nunique()

print(f"Total rows: {len(df)}")
print(f"Unique kernels (path + function): {n_unique_kernels}")
print(f"\nConfigs per kernel (unique block configs):")
print(configs_per_kernel.describe())
print(f"\nRun IDs per (kernel, config) — expected ~15:")
#print(runs_per_config.describe())

# Sanity check
print(f"\nSanity check: {n_unique_kernels} kernels × configs × 15 runs = {len(df)} rows?")
