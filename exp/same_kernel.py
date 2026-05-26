import pandas as pd
from pathlib import Path
from ast import literal_eval

df = pd.read_csv('data/kernel_list.csv')
#Parse the variables column first
print("Parsing variables column...")
df['variables_parsed'] = df['variables'].apply(literal_eval)
df['num_params'] = df['variables_parsed'].apply(len)
print("="*80)
print("Understanding Duplicate Filenames")
print("="*80)
# Example: AccuracyDivideKernel appears 341 times
kernel_name = "AccuracyDivideKernel"
matches = df[df['function'] == kernel_name]
print(f"\nAnalysis of '{kernel_name}' (appears {len(matches)} times):")
print(f"   Unique repositories: {matches['Repo'].nunique()}")
print(f"   Total instances: {len(matches)}")
print("\n   First 10 instances:")
print(matches[['Repo', 'underdirectory', 'function', 'num_params']].head(10))
print(f"\nUnique repos: {matches['Repo'].nunique()}")
print(f"Total instances: {len(matches)}")
if matches['Repo'].nunique() == len(matches):
    print("Each instance is from a DIFFERENT repository!")
    print("These are 341 different projects using the same kernel")
else:
    print("Some repos have multiple copies")

#checking parameter consistency
print(f"\nparameter Analysis:")
param_counts = matches['num_params'].value_counts()
print(f"Different parameter counts: {len(param_counts)}")
for count, freq in param_counts.items():
    print(f"{count} params: {freq} instances")
# show sample of different repos
print(f"\nSample repos using this kernel:")
sample_repos = matches['Repo'].unique()[:10]
for repo in sample_repos:
    print(f"Repo {repo}")

common_kernels = [
    'downscale',
    'add', 
    'kernel',
    'addKernel',
    'sync_conv_groups'
]

summary = []
for kname in common_kernels:
    matches = df[df['function'] == kname]
    if len(matches) > 0:
        unique_repos = matches['Repo'].nunique()
        total_instances = len(matches)
        # Check if same repo has multiple
        multi = matches.groupby('Repo').size()
        repos_with_multi = (multi > 1).sum()
        summary.append({
            'kernel': kname,
            'total': total_instances,
            'unique_repos': unique_repos,
            'repos_with_duplicates': repos_with_multi,
            'is_one_per_repo': unique_repos == total_instances
        })
        print(f"\n{kname}:")
        print(f"   Total instances: {total_instances}")
        print(f"   Unique repositories: {unique_repos}")
        
        if unique_repos == total_instances:
            print(f"One per repository (different projects)")
        else:
            print(f"Some repos have multiple copies: {repos_with_multi} repos")
            multiples = matches[matches.duplicated(subset=['Repo'], keep=False)]
            multi_repos = multiples.groupby('Repo')['underdirectory'].apply(list)
            print(f"   Example duplicates:")
            for repo, subdirs in list(multi_repos.items())[:3]:
                print(f"      Repo {repo}: subdirs {subdirs}")

summary_df = pd.DataFrame(summary)
print(summary_df.to_string(index=False))

print("\n" + "="*80)
print("Conclusion")
print("="*80)

one_per_repo = summary_df['is_one_per_repo'].sum()
total_checked = len(summary_df)


print("\nCode Content Check (Sample)")

def check_code_identity(kernel_name, num_samples=5):
    """Check if same-named kernels actually have identical code"""
    matches = df[df['function'] == kernel_name]
    samples = matches.head(num_samples)
    print(f"\nChecking actual code for '{kernel_name}':")
    codes = []
    for idx, row in samples.iterrows():
        repo = row['Repo']
        subdir = row['underdirectory']
        kernel_dir = Path(f"data/kernels/{repo}/{subdir}")
        cu_files = list(kernel_dir.glob('*.cu'))
        kernel_cu = [f for f in cu_files if f.name != 'main.cu']
        if kernel_cu:
            try:
                with open(kernel_cu[0], 'r', encoding='utf-8', errors='ignore') as f:
                    code = f.read()
                    codes.append({
                        'repo': repo,
                        'subdir': subdir,
                        'lines': len(code.split('\n')),
                        'chars': len(code),
                        'file': kernel_cu[0].name
                    })
            except:
                pass
    for c in codes:
        print(f"   Repo {c['repo']}/{c['subdir']}: {c['lines']} lines, {c['chars']} chars")
    
    if len(codes) > 1:
        #check if all same size (likely identical)
        sizes = [c['chars'] for c in codes]
        if len(set(sizes)) == 1:
            print(f"All have SAME size → likely identical code")
        else:
            print(f"Different sizes → likely DIFFERENT implementations")

# Check a few examples
for kname in ['AccuracyDivideKernel', 'add', 'kernel']:
    check_code_identity(kname)

