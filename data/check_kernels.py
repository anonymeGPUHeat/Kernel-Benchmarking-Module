import csv
import os
import re

# Read the CSV
kernels_without_loop = []
kernels_with_loop = []
kernels_skipped = []

with open('ultimate_list_final_GC.csv', 'r') as f:
    reader = csv.DictReader(f)
    for idx, row in enumerate(reader):
        if idx % 100 == 0:
            print(f"Processing row {idx}...", flush=True)
        
        repo = row['Repo'].strip()
        underdirectory = row['underdirectory'].strip()
        function_name = row['function'].strip()
        
        # Construct the kernel file path
        kernel_dir = f"kernels/{repo}/{underdirectory}"
        kernel_file = f"{kernel_dir}/{function_name}.cu"
        
        if not os.path.exists(kernel_file):
            kernels_skipped.append((repo, underdirectory, function_name, "file not found"))
            continue
        
        # Read the kernel file
        try:
            with open(kernel_file, 'r') as kf:
                content = kf.read()
                
            # Check for the loop
            if 'ls_cat_iter_20' in content:
                kernels_with_loop.append((repo, underdirectory, function_name))
            else:
                kernels_without_loop.append((repo, underdirectory, function_name))
        except Exception as e:
            kernels_skipped.append((repo, underdirectory, function_name, str(e)))

print(f"\nKernels WITH loop: {len(kernels_with_loop)}")
print(f"Kernels WITHOUT loop: {len(kernels_without_loop)}")
print(f"Kernels SKIPPED: {len(kernels_skipped)}")

# Save results
with open('kernels_without_loop.txt', 'w') as f:
    for repo, underdirectory, function_name in kernels_without_loop[:50]:
        f.write(f"{repo},{underdirectory},{function_name}\n")

print("\nFirst 50 kernels without loop saved to kernels_without_loop.txt")
if kernels_without_loop:
    print("Examples:")
    for repo, underdirectory, function_name in kernels_without_loop[:10]:
        print(f"  {repo},{underdirectory},{function_name}")
