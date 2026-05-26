import pandas as pd
from pathlib import Path
from ast import literal_eval
import hashlib

#load and prepare data
df = pd.read_csv('data/kernel_list.csv')
df['variables_parsed'] = df['variables'].apply(literal_eval)
df['num_params'] = df['variables_parsed'].apply(len)
#find all kernels with multiple implementations
kernel_counts = df['function'].value_counts()
multi_impl_kernels = kernel_counts[kernel_counts > 1]
print(f"\nTotal unique kernel names: {len(kernel_counts)}")
print(f"Kernels with multiple implementations: {len(multi_impl_kernels)}")
print(f"Total kernel instances: {len(df)}")
# Analyze each kernel with multiple implementations
results = []
def get_code_hash(repo, subdir, function_name):
    """Get hash of kernel code"""
    kernel_dir = Path(f"data/kernels/{repo}/{subdir}")
    cu_files = list(kernel_dir.glob('*.cu'))
    kernel_cu = [f for f in cu_files if f.name != 'main.cu']
    if kernel_cu:
        try:
            with open(kernel_cu[0], 'rb') as f:
                code = f.read()
                return hashlib.md5(code).hexdigest(), len(code), len(code.split(b'\n'))
        except:
            pass
    return None, None, None
print("Processing", end="", flush=True)
for idx, (kernel_name, count) in enumerate(multi_impl_kernels.items()):
    if idx % 50 == 0:
        print(".", end="", flush=True)
    matches = df[df['function'] == kernel_name]
    #get code hashes for all instances
    code_hashes = []
    sizes = []
    lines = []
    for _, row in matches.iterrows():
        code_hash, size, num_lines = get_code_hash(row['Repo'], row['underdirectory'], kernel_name)
        if code_hash:
            code_hashes.append(code_hash)
            sizes.append(size)
            lines.append(num_lines)
    if code_hashes:
        unique_hashes = len(set(code_hashes))
        unique_sizes = len(set(sizes))
        #determine if identical or different
        if unique_hashes == 1:
            status = "IDENTICAL"
        elif unique_sizes == 1:
            status = "SAME_SIZE"  # Same size but different content (rare)
        else:
            status = "DIFFERENT"
        results.append({
            'kernel_name': kernel_name,
            'total_instances': count,
            'unique_repos': matches['Repo'].nunique(),
            'checked_instances': len(code_hashes),
            'unique_code_hashes': unique_hashes,
            'unique_sizes': unique_sizes,
            'min_size': min(sizes) if sizes else 0,
            'max_size': max(sizes) if sizes else 0,
            'min_lines': min(lines) if lines else 0,
            'max_lines': max(lines) if lines else 0,
            'status': status
        })
print(" Done!\n")

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('total_instances', ascending=False)
print("="*80)
print("Summary Statistics")
print("="*80)
status_counts = results_df['status'].value_counts()
print(f"\nCode Uniqueness Breakdown:")
for status, count in status_counts.items():
    pct = count / len(results_df) * 100
    print(f"   {status}: {count} kernel names ({pct:.1f}%)")
print(f"\nDistribution:")
identical = results_df[results_df['status'] == 'IDENTICAL']
different = results_df[results_df['status'] == 'DIFFERENT']
print(f"   Identical code across repos: {len(identical)} kernels")
print(f"   Different implementations: {len(different)} kernels")
# Calculate total instances
total_identical_instances = identical['total_instances'].sum()
total_different_instances = different['total_instances'].sum()
print(f"\n   Total kernel instances with identical code: {total_identical_instances}")
print(f"   Total kernel instances with different code: {total_different_instances}")
print("\n" + "="*80)
print("Top 30 Kernels by Instance Count")
print("="*80)
print("\n{:<35} {:>8} {:>8} {:>8} {:>12}".format(
    "Kernel Name", "Count", "Repos", "Unique", "Status"))
print("-"*80)

print("\nThese kernels appear in many repos but are always IDENTICAL:")
identical_sorted = identical.sort_values('total_instances', ascending=False)

for _, row in identical_sorted.head(20).iterrows():
    print(f"\n   {row['kernel_name']}")
    print(f"      Appears in: {row['unique_repos']} different repositories")
    print(f"      All instances: {row['total_instances']}")
    print(f"      Code size: {row['min_size']} bytes, {row['min_lines']} lines")

print("\n" + "="*80)
print("Detailed Analysis: DIFFERENT Implementations (Top 20)")
print("="*80)

print("\nThese kernels have different implementations across repos:")
different_sorted = different.sort_values('total_instances', ascending=False)

for _, row in different_sorted.head(20).iterrows():
    size_range = f"{row['min_size']}-{row['max_size']}" if row['min_size'] != row['max_size'] else str(row['min_size'])
    lines_range = f"{row['min_lines']}-{row['max_lines']}" if row['min_lines'] != row['max_lines'] else str(row['min_lines'])
    print(f"\n   {row['kernel_name']}")
    print(f"      Total instances: {row['total_instances']} (in {row['unique_repos']} repos)")
    print(f"      Unique implementations: {row['unique_code_hashes']}")
    print(f"      Size range: {size_range} bytes")
    print(f"      Lines range: {lines_range} lines")

duplication_rate = (total_identical_instances / (total_identical_instances + total_different_instances)) * 100

# Save results
results_df.to_csv('kernel_uniqueness_analysis.csv', index=False)
