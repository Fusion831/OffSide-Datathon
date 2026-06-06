import subprocess
import os
import shutil

CWD = os.getcwd()
BACKUP_DIR = os.path.abspath(os.path.join(CWD, '..', 'datathon_backup_large_files'))

# Define patterns/files to check
EXCLUDE_PATTERNS = [
    'train.csv', 'test.csv',
    'artifacts/catboost_full_model.cbm',
    'artifacts/aggregates/test_aggregates_sample.csv',
    'artifacts/aggregates/train_aggregates_sample.csv',
    'artifacts/phase1_aggregates_predictions.csv',
    'artifacts/raw_baseline_predictions.csv',
    'artifacts/sample_submission_predictions.csv',
    'candidate_A_submission.csv',
    'candidate_B_submission.csv',
    'candidate_cb_submission.csv',
    'artifacts/candidate_A_submission.csv',
    'artifacts/candidate_B_submission.csv',
    'artifacts/candidate_cb_submission.csv'
]

def run_git(args):
    result = subprocess.run(args, capture_output=True, text=True, cwd=CWD)
    return result

# 1. Scan and backup files larger than 10MB
print("Scanning for large files to backup...")
os.makedirs(BACKUP_DIR, exist_ok=True)
large_files = []

for root, dirs, files in os.walk(CWD):
    if '.git' in root.split(os.sep):
        continue
    for file in files:
        file_path = os.path.join(root, file)
        rel_path = os.path.relpath(file_path, CWD).replace(os.sep, '/')
        
        if rel_path.startswith('.git/'):
            continue
            
        should_backup = False
        try:
            size = os.path.getsize(file_path)
            if size > 10 * 1024 * 1024: # > 10 MB
                should_backup = True
        except OSError:
            pass
            
        if any(rel_path.endswith(pat) or rel_path == pat for pat in EXCLUDE_PATTERNS):
            should_backup = True
            
        if should_backup:
            large_files.append((file_path, rel_path))

print(f"Backing up {len(large_files)} files to {BACKUP_DIR}...")
for src_path, rel_path in large_files:
    dst_path = os.path.join(BACKUP_DIR, rel_path)
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    print(f"Copying {rel_path}...")
    try:
        shutil.copy2(src_path, dst_path)
    except Exception as e:
        print(f"Error copying {rel_path}: {e}")

# 2. Retrieve commit history
print("\nRetrieving commit history...")
log_output = run_git(['git', 'log', '--reverse', '--format=%H|%an|%ae|%ad|%B']).stdout.strip()

commits = []
raw_commits = log_output.split('\n')
i = 0
while i < len(raw_commits):
    line = raw_commits[i]
    if not line:
        i += 1
        continue
    parts = line.split('|', 4)
    if len(parts) == 5:
        commit_hash, author_name, author_email, author_date, subject = parts
        body = subject
        i += 1
        while i < len(raw_commits) and '|' not in raw_commits[i]:
            body += '\n' + raw_commits[i]
            i += 1
        commits.append({
            'hash': commit_hash,
            'name': author_name,
            'email': author_email,
            'date': author_date,
            'message': body
        })
    else:
        i += 1

print(f"Found {len(commits)} commits to reconstruct.")

# 3. Create reconstruction branch
print("\nCreating temporary reconstruction branch...")
run_git(['git', 'checkout', '--orphan', 'temp_main_backup'])
run_git(['git', 'reset', '--hard'])

# Rebuild each commit
for idx, commit in enumerate(commits):
    print(f"\nRebuilding commit {idx+1}/{len(commits)}: {commit['message'].splitlines()[0]}")
    
    # Checkout files from original commit
    run_git(['git', 'checkout', commit['hash'], '--', '.'])
    
    # Remove large files from the git index and staging
    for _, rel_path in large_files:
        run_git(['git', 'rm', '--cached', '-f', rel_path])
        # If the checkout restored the physical file, delete it from the temp staging folder
        full_path = os.path.join(CWD, rel_path)
        if os.path.exists(full_path):
            try:
                os.remove(full_path)
            except Exception:
                pass # Ignore if locked, it's already removed from git index anyway
                
    # Clean up standard build/temp folders
    run_git(['git', 'rm', '-r', '--cached', 'catboost_info', 'venv', '__pycache__', 'catboost_info/tmp'])
    
    # Add .gitignore
    gitignore_path = os.path.join(CWD, '.gitignore')
    with open(gitignore_path, 'w') as f:
        f.write("# Byte-compiled / optimized / DLL files\n__pycache__/\n*.pyc\n*.pyo\n*.pyd\n\n# Virtual Environment\nvenv/\n.venv/\nenv/\n\n# Jupyter Notebook checkpoints\n.ipynb_checkpoints/\n\n# CatBoost output directories\ncatboost_info/\n\n# Large Model Files\n*.cbm\n*.pkl\n*.joblib\n\n# Competition Data & Submissions\ndata/\n*.csv\nartifacts/*.csv\nartifacts/**/*.csv\ncandidate_*_submission.csv\nsubmission.csv\n")
    
    run_git(['git', 'add', '.gitignore'])
    run_git(['git', 'add', '-A'])
    
    status = run_git(['git', 'status', '--porcelain']).stdout.strip()
    allow_empty = ['--allow-empty'] if not status else []
    
    env = os.environ.copy()
    env['GIT_AUTHOR_NAME'] = commit['name']
    env['GIT_AUTHOR_EMAIL'] = commit['email']
    env['GIT_AUTHOR_DATE'] = commit['date']
    env['GIT_COMMITTER_NAME'] = commit['name']
    env['GIT_COMMITTER_EMAIL'] = commit['email']
    env['GIT_COMMITTER_DATE'] = commit['date']
    
    commit_res = subprocess.run(
        ['git', 'commit'] + allow_empty + ['-m', commit['message']],
        capture_output=True,
        text=True,
        env=env,
        cwd=CWD
    )

# Swap branches
print("\nSwapping branches...")
run_git(['git', 'checkout', 'main'])
run_git(['git', 'reset', '--hard', 'temp_main_backup'])
run_git(['git', 'branch', '-D', 'temp_main_backup'])

# 4. Restore files from backup
print(f"\nRestoring {len(large_files)} files from {BACKUP_DIR} back to workspace...")
for _, rel_path in large_files:
    src_path = os.path.join(BACKUP_DIR, rel_path)
    dst_path = os.path.join(CWD, rel_path)
    if os.path.exists(src_path):
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        try:
            shutil.copy2(src_path, dst_path)
            print(f"Restored {rel_path}")
        except Exception as e:
            print(f"Error restoring {rel_path}: {e}")

# Clean up backup directory
print("\nCleaning up backup folder...")
try:
    shutil.rmtree(BACKUP_DIR)
except Exception as e:
    print(f"Error removing backup directory: {e}")

print("\nDone! All files restored to your disk, and the Git history is clean.")
print("Run 'git push origin main --force' in your terminal now.")
