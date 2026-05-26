import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', 100)
df = pd.read_csv('data/kernel_list.csv')
print(f"\nDataset Overview")
print(f"Total kernels: {len(df)}")
print(f"Columns: {list(df.columns)}")
print(f"\nFirst few rows:")
print(df.head())
print("\n" + "="*70)
print("File Structure Analysis")
print("="*70)
#get all kernel directories
kernel_base_path = Path('data/kernels')
repo_dirs = sorted([d for d in kernel_base_path.iterdir() if d.is_dir()])
print(f"\nTotal repository directories: {len(repo_dirs)}")
print(f"Repository IDs: {sorted([int(d.name) for d in repo_dirs[:10]])}...")
#count files in each repo
repo_stats = []
for repo_dir in repo_dirs:
    repo_id = int(repo_dir.name)
    subdirs = [d for d in repo_dir.iterdir() if d.is_dir()]
    total_files = len(list(repo_dir.rglob('*.cu')))
    repo_stats.append({
        'repo_id': repo_id,
        'num_subdirs': len(subdirs),
        'num_cu_files': total_files
    })

repo_df = pd.DataFrame(repo_stats)
print(f"\nRepository Statistics:")
print(repo_df.describe())

print("\n" + "="*70)
print("CUDA File Analysis")
print("="*70)

all_cu_files = list(kernel_base_path.rglob('*.cu'))
print(f"\nTotal .cu files found: {len(all_cu_files)}")
file_types = defaultdict(int)
for cu_file in all_cu_files:
    if cu_file.name == 'main.cu':
        file_types['main.cu'] += 1
    else:
        file_types['kernel_files'] += 1
print(f"\nmain.cu files: {file_types['main.cu']}")
print(f"Kernel .cu files: {file_types['kernel_files']}")
kernel_files = [f for f in all_cu_files if f.name != 'main.cu']
kernel_names = [f.name for f in kernel_files]
print(f"\nMost common kernel file names:")
name_counts = Counter(kernel_names).most_common(20)
for name, count in name_counts:
    print(f"  {name}: {count}")


#create mapping from CSV to file paths
from ast import literal_eval
df['variables_parsed'] = df['variables'].apply(literal_eval)
df['num_params'] = df['variables_parsed'].apply(len)

#function to find kernel file
def find_kernel_files(row):
    repo_id = row['Repo']
    subdir = row['underdirectory']
    kernel_dir = kernel_base_path / str(repo_id) / str(subdir)
    if kernel_dir.exists():
        cu_files = list(kernel_dir.glob('*.cu'))
        kernel_cu = [f for f in cu_files if f.name != 'main.cu']
        main_cu = kernel_dir / 'main.cu'
        includes = kernel_dir / 'includes.h'
        return {
            'kernel_dir': str(kernel_dir),
            'kernel_cu': str(kernel_cu[0]) if kernel_cu else None,
            'main_cu': str(main_cu) if main_cu.exists() else None,
            'includes_h': str(includes) if includes.exists() else None,
            'num_files': len(list(kernel_dir.glob('*')))
        }
    return None

#sample a few entries to verify
print("\nSample kernel file mappings:")
for idx in range(min(5, len(df))):
    row = df.iloc[idx]
    files = find_kernel_files(row)
    print(f"\nRepo {row['Repo']}/{row['underdirectory']}: {row['function']}")
    if files:
        print(f"  Kernel file: {Path(files['kernel_cu']).name if files['kernel_cu'] else 'NOT FOUND'}")
        print(f"  Total files: {files['num_files']}")
print("\n" + "="*70)
print("CUDA Code Content Analysis")
print("="*70)

# load a sample kernel to see structure
def load_kernel_code(row):
    files = find_kernel_files(row)
    if files and files['kernel_cu']:
        try:
            with open(files['kernel_cu'], 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
        except:
            return None
    return None

sample_size = len(df)
code_stats = []

for idx in range(sample_size):
    code = load_kernel_code(df.iloc[idx])
    if code:
        code_stats.append({
            'repo': df.iloc[idx]['Repo'],
            'function': df.iloc[idx]['function'],
            'lines': len(code.split('\n')),
            'chars': len(code),
            'has_shared_mem': '__shared__' in code,
            'has_syncthreads': '__syncthreads()' in code,
            'has_atomics': 'atomic' in code.lower(),
            'has_texture': 'texture' in code.lower()
        })

code_df = pd.DataFrame(code_stats)
print(f"\nCode Statistics (from {len(code_df)} kernels):")
print(code_df[['lines', 'chars']].describe())

print("Visualizations\n")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
# 1. Parameter count distribution
axes[0, 0].hist(df['num_params'], bins=30, edgecolor='black', color='skyblue')
axes[0, 0].set_title('Distribution of Kernel Parameters')
axes[0, 0].set_xlabel('Number of Parameters')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].grid(alpha=0.3)
# 2. Top repositories by kernel count
top_repos = df['Repo'].value_counts().head(15)
axes[0, 1].barh(range(len(top_repos)), top_repos.values, color='coral')
axes[0, 1].set_yticks(range(len(top_repos)))
axes[0, 1].set_yticklabels([f"Repo {r}" for r in top_repos.index])
axes[0, 1].set_xlabel('Number of Kernels')
axes[0, 1].set_title('Top 15 Repositories')
axes[0, 1].grid(alpha=0.3, axis='x')
# 3. Code length distribution
if len(code_df) > 0:
    axes[1, 0].hist(code_df['lines'], bins=30, edgecolor='black', color='lightgreen')
    axes[1, 0].set_title('Kernel Code Length (Lines)')
    axes[1, 0].set_xlabel('Lines of Code')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].grid(alpha=0.3)
# 4. Kernel features
if len(code_df) > 0:
    features = ['has_shared_mem', 'has_syncthreads', 'has_atomics', 'has_texture']
    feature_counts = [code_df[f].sum() for f in features]
    feature_labels = ['Shared\nMemory', '__syncthreads()', 'Atomics', 'Textures']
    axes[1, 1].bar(feature_labels, feature_counts, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A'])
    axes[1, 1].set_title('CUDA Features Usage')
    axes[1, 1].set_ylabel('Number of Kernels')
    axes[1, 1].grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('lscat_analysis.png', dpi=150, bbox_inches='tight')
print("Saved visualization to 'lscat_analysis.png'")
plt.show()

