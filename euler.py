"""ETH Euler (Slurm) support for EXECUTION_TARGET = "euler".

The notebook runs on the MacBook. On Euler the login node is used only for file transfer and Slurm commands
(sbatch, squeue); every ED/DMRG computation runs inside a Slurm array task on a compute node.

prepare(alphas, sizes, extreme)       called from the notebook (MacBook). Writes
                                      euler/tasks.json   one task per alpha (+ one for the extreme-alpha ED)
                                      euler/pw2_fss.sbatch   the Slurm array script
                                      and prints the exact manual commands. It never connects, transfers or submits.
push(), submit(), status(), wait(), pull()
                                      optional (config.EULER_AUTO): run those same commands from the notebook,
                                      via ssh/rsync from the MacBook (password-free SSH required). On the login
                                      node they run only mkdir, sbatch and squeue. dry_run=True only prints them.
python3 euler.py run TASKS INDEX      executed by the batch script on a compute node: runs task INDEX.

Each alpha task runs the same sequence as the notebook in "macbook" mode, with the existing functions:
ED scan + refinement, then for each DMRG size fss.make_jobs -> worker.py -> fss.make_refine_jobs -> worker.py.
Results go to the usual results/{ed,dmrg}/N.../alpha....jsonl files (store.py): every alpha writes only its own
files, so array tasks never touch the same file, and stored points are skipped as always."""
import os, sys, json, subprocess, shlex
import config

TASKS, SCRIPT, LOGS, JOBDIR = 'euler/tasks.json', 'euler/pw2_fss.sbatch', 'euler/logs', 'euler/jobs'
# settings copied into tasks.json, so notebook overrides of config reach the compute nodes
SNAPSHOT = ['ED_SIZES', 'ED_NPTS', 'CHI', 'NPTS', 'REL_WIDTH', 'REFINE_NPTS', 'REFINE_REL',
            'FIT_REL', 'FIT_MIN_PTS', 'FIT_DEG', 'EXTREME']

def _sbatch_text(ntasks):
    opt = [('--account', config.SLURM_ACCOUNT), ('--partition', config.SLURM_PARTITION),
           ('--cpus-per-task', config.SLURM_CPUS), ('--mem-per-cpu', config.SLURM_MEM_PER_CPU),
           ('--time', config.SLURM_TIME)]
    lines = ['#!/bin/bash',
             '#SBATCH --job-name=pw2_fss',
             f'#SBATCH --array=0-{ntasks - 1}',
             f'#SBATCH --chdir={config.EULER_PROJECT_DIR}',
             f'#SBATCH --output={LOGS}/pw2_fss_%A_%a.out']
    lines += [f'#SBATCH {k}={v}' for k, v in opt if v is not None] + list(config.SLURM_EXTRA)
    lines += ['', 'set -eo pipefail', '# environment (config.EULER_SETUP)'] + list(config.EULER_SETUP)
    lines += ['export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}',
              'export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$OMP_NUM_THREADS',
              'echo "task $SLURM_ARRAY_TASK_ID of job $SLURM_ARRAY_JOB_ID on $(hostname), $(date)"',
              f'{config.EULER_PYTHON} -c "import tenpy, scipy, numpy; print(\'tenpy\', tenpy.__version__)"',
              f'{config.EULER_PYTHON} euler.py run {TASKS} "$SLURM_ARRAY_TASK_ID"',
              'echo "finished $(date)"', '']
    return '\n'.join(lines)

def prepare(alphas, sizes, extreme=False):
    """Write euler/tasks.json and euler/pw2_fss.sbatch for the given alphas and DMRG sizes, and print the
    manual commands. Nothing is executed on Euler."""
    if not config.EULER_PROJECT_DIR:
        raise ValueError('Set config.EULER_PROJECT_DIR (absolute path of this project folder on Euler) first.')
    tasks = [dict(kind='alpha', alpha=a, sizes=list(sizes)) for a in alphas]
    if extreme: tasks.append(dict(kind='extreme'))
    os.makedirs(LOGS, exist_ok=True); os.makedirs(JOBDIR, exist_ok=True)
    settings = {k: getattr(config, k) for k in SNAPSHOT}
    json.dump(dict(settings=settings, tasks=tasks), open(TASKS, 'w'), indent=1)
    with open(SCRIPT, 'w') as f: f.write(_sbatch_text(len(tasks)))
    print(f'wrote {TASKS} ({len(tasks)} array tasks: {len(alphas)} alphas x sizes {list(sizes)}'
          + (' + extreme-alpha ED' if extreme else '') + f') and {SCRIPT}')
    unset = [n for n in ['SLURM_ACCOUNT', 'SLURM_PARTITION', 'SLURM_CPUS', 'SLURM_MEM_PER_CPU', 'SLURM_TIME']
             if getattr(config, n) is None]
    if unset: print('not set (omitted from the script, cluster defaults apply):', ', '.join(unset))
    if not config.EULER_SETUP: print('EULER_SETUP is empty: the compute node must find numpy, scipy and physics-tenpy '
                                     f'with {config.EULER_PYTHON} as is.')
    commands()

def commands():
    """Print the exact manual commands for one Euler round trip."""
    login, rdir = config.EULER_LOGIN, config.EULER_PROJECT_DIR
    user = login.split('@')[0]; here = shlex.quote(os.getcwd())
    print(f'''
=== manual commands ({'EULER_AUTO is on: the notebook now runs step 2 and the sbatch of step 3 itself; cell 3e does squeue and step 4' if getattr(config, 'EULER_AUTO', False) else 'nothing has been run: paste them in a terminal, or set config.EULER_AUTO = True'}) ===
# 1. MacBook: go to the project folder
cd {here}

# 2. MacBook: create the remote folder once, then copy the project including results/ (file transfer only).
#    -u keeps files that are newer on Euler, so results not yet copied back are never overwritten.
ssh {login} "mkdir -p {rdir}"
rsync -avu --exclude '__pycache__' --exclude '.ipynb_checkpoints' ./ {login}:{rdir}/

# 3. Log in to Euler (login node: Slurm commands only)
ssh {login}
cd {rdir}
sbatch {SCRIPT}
squeue -u {user}
#    progress of a task: tail {LOGS}/pw2_fss_<jobid>_<task>.out ; when squeue shows no more jobs: exit

# 4. MacBook: copy the results back into the existing results/ folder.
#    --backup keeps any local file that would be replaced as <name>.before_euler (ignored by the analysis;
#    its points can be merged with store.migrate(['<file>.before_euler'])).
cd {here}
rsync -av --backup --suffix=.before_euler {login}:{rdir}/results/ ./results/
rsync -av {login}:{rdir}/{LOGS}/ ./{LOGS}/

# 5. Notebook: rerun sections 4 and 5 (analysis reads results/ as usual).
''')

# ---------------- optional automation (config.EULER_AUTO); everything runs from the MacBook ----------------
LAST_JOB = 'euler/last_job.txt'

def _remote():
    d = config.EULER_PROJECT_DIR
    if not d: raise ValueError('Set config.EULER_PROJECT_DIR first.')
    if any(ch.isspace() for ch in d): raise ValueError('EULER_PROJECT_DIR must not contain spaces.')
    return config.EULER_LOGIN, d

def _rsync():
    return getattr(config, 'EULER_RSYNC', 'rsync')      # older config.py files lack this setting

def _ssh(remote_cmd):
    return ['ssh', '-o', 'BatchMode=yes', config.EULER_LOGIN, remote_cmd]   # BatchMode: fail instead of prompting

def _exec(cmd, dry_run=False, check=True):
    print('$ ' + ' '.join(shlex.quote(c) for c in cmd), flush=True)
    if dry_run: return ''
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = (p.stdout + p.stderr).strip()
    if out: print(out[-3000:])
    if check and p.returncode: raise RuntimeError(f'command failed (exit {p.returncode}): {cmd[0]}')
    return p.stdout

def push(dry_run=False):
    """Create the remote folder (once) and copy the project, including results/, to Euler.
    -u keeps files that are newer on Euler (results not yet copied back are never overwritten)."""
    login, d = _remote()
    _exec(_ssh(f'mkdir -p {shlex.quote(d)}'), dry_run)
    _exec([_rsync(), '-avu', '-e', 'ssh -o BatchMode=yes', '--exclude', '__pycache__',
           '--exclude', '.ipynb_checkpoints', './', f'{login}:{d}/'], dry_run)

def submit(array=None, dry_run=False):
    """sbatch on the login node; array (e.g. '0' or '1-23') restricts the tasks. Returns the job id."""
    login, d = _remote()
    opt = f'--array={array} ' if array is not None else ''
    out = _exec(_ssh(f'cd {shlex.quote(d)} && sbatch {opt}{SCRIPT}'), dry_run)
    job = out.strip().split()[-1] if out.strip().startswith('Submitted batch job') else None
    if job:
        with open(LAST_JOB, 'w') as f: f.write(job + '\n')
        print('job id', job, f'(saved in {LAST_JOB})')
    return job

def status(dry_run=False):
    """squeue -u <user> on the login node. Returns the number of queued/running tasks of the last job."""
    login, _ = _remote(); user = login.split('@')[0]
    _exec(_ssh(f'squeue -u {user}'), dry_run)
    if dry_run or not os.path.exists(LAST_JOB): return None
    job = open(LAST_JOB).read().strip()
    left = len([l for l in _exec(_ssh(f'squeue -h -r -j {job}'), check=False).splitlines() if l.strip()]) if job else 0   # -r: one line per array task
    print(f'last job {job}: {left} task(s) still queued or running')
    return left

def wait(poll_minutes=5):
    """Poll squeue (one light ssh call every poll_minutes) until the last submitted job has left the queue."""
    import time
    while True:
        left = status()
        if not left: return
        time.sleep(60*poll_minutes)

def pull(dry_run=False):
    """Copy results (and logs) back into the local results/ folder. Local files that would be replaced are kept as
    <name>.before_euler. Safe to run while the job is still running (partial results are simply incomplete)."""
    login, d = _remote()
    _exec([_rsync(), '-av', '-e', 'ssh -o BatchMode=yes', '--backup', '--suffix=.before_euler',
           f'{login}:{d}/results/', './results/'], dry_run)
    _exec([_rsync(), '-av', '-e', 'ssh -o BatchMode=yes', f'{login}:{d}/{LOGS}/', f'./{LOGS}/'], dry_run)

def run_task(tasks_file, index):
    """Compute-node entry point: run task `index` of tasks_file."""
    spec = json.load(open(tasks_file))
    for k, v in spec['settings'].items():          # JSON turns int dict keys into strings
        setattr(config, k, {int(n): x for n, x in v.items()} if isinstance(v, dict) else v)
    t = spec['tasks'][index]; print('task', index, t, flush=True)
    import ed, fss
    worker = lambda jobs: subprocess.run([sys.executable, 'worker.py', jobs], check=True)
    if t['kind'] == 'extreme':
        fss.extreme_scan(); return
    a = t['alpha']; os.makedirs(JOBDIR, exist_ok=True)
    ed.scan([a], config.ED_SIZES, config.ED_NPTS)             # notebook section 2
    fss.make_refine_jobs(config.ED_SIZES[-1], [a])
    for N in t['sizes']:                                       # notebook section 3d
        tag = f'{JOBDIR}/N{N:03d}_alpha{a:+.3f}'
        fss.make_jobs(N, [a], out=f'{tag}.json'); worker(f'{tag}.json')
        fss.make_refine_jobs(N, [a], out=f'{tag}_refine.json'); worker(f'{tag}_refine.json')

if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == 'run':
        run_task(sys.argv[2], int(sys.argv[3]))
    else:
        print(__doc__)
