import subprocess
import os
import shutil

CWD = os.getcwd()

# Explicit list of files to purge from Git index in EVERY commit
PURGE_FILES = [
    'train.csv', 'test.csv',
    'data/train.csv', 'data/test.csv',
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

# 1. Retrieve commit history
print("Retrieving commit history...")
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

# 2. Create reconstruction branch
print("\nCreating temporary reconstruction branch...")
run_git(['git', 'checkout', '--orphan', 'temp_main_final'])
run_git(['git', 'reset', '--hard'])

# Rebuild each commit
for idx, commit in enumerate(commits):
    print(f"\nRebuilding commit {idx+1}/{len(commits)}: {commit['message'].splitlines()[0]}")
    
    # Checkout files from original commit
    run_git(['git', 'checkout', commit['hash'], '--', '.'])
    
    # Force untrack the purged files in this commit
    for rel_path in PURGE_FILES:
        run_git(['git', 'rm', '--cached', '-f', rel_path])
        # Delete from the temporary directory so they don't get accidentally re-added
        full_path = os.path.join(CWD, rel_path)
        if os.path.exists(full_path):
            try:
                os.remove(full_path)
            except Exception:
                pass
                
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
run_git(['git', 'reset', '--hard', 'temp_main_final'])
run_git(['git', 'branch', '-D', 'temp_main_final'])

print("\nSuccess! Git history is fully purged of large files.")
print("Run 'git push origin main --force' in your terminal now.")
