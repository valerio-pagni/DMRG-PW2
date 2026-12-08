"""Settings for the PW2 TFIM quantum FSS pipeline."""
# alpha values
DEMO_ALPHAS  = [0.5, 1.3, -1.3]
SWEEP_ALPHAS = [-4.0, -3.5, -3.0, -2.5, -2.0, -1.75, -1.5, -1.25, -1.0, -0.75, -0.5, -0.25,
                0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0]

ED_SIZES = [8, 16]          # exact diagonalisation
ED_NPTS  = 41               # field points per (alpha, N) for ED

# DMRG bond dimension per size (raise for production; check with the convergence cell)
CHI = {32: 64, 64: 128, 128: 192}
NPTS = 9                    # coarse field points per (alpha, N) for DMRG (+5 refined at the crossing)
# DMRG field window: g_est * (1 -/+ REL_WIDTH[N]), g_est from the previous pair crossing
REL_WIDTH = {32: 0.25, 64: 0.15, 128: 0.10}

# ---- exponent extraction (can be changed in the notebook before the analysis cells) ----
FIT_REL     = 0.05   # local fits at a crossing use the points with |h/g_c - 1| <= FIT_REL ...
FIT_MIN_PTS = 5      # ... if there are at least this many (else: cubic spline through all points)
FIT_DEG     = 2      # polynomial degree of the local fits of U(h) and log Delta(h)
REFINE_NPTS = 5      # extra field points added around each new pair crossing ...
REFINE_REL  = 0.04   # ... within +-REFINE_REL * g_c
EXTRAP_PAIRS = None  # pairs used in y(N) = y_inf + c N^-omega: None = all, k = the k largest (needs >= 3)
EXTRAP_MIN_OMEGA = 0.3   # fits with smaller omega are flagged unreliable (3 points cannot pin down y_inf)

# ---- ultrametric limit: ED only, alpha beyond the DMRG sweep (sizes limited by double precision) ----
EXTREME = [(-6.0, [4, 8, 16]), (-10.0, [4, 8, 16]), (-20.0, [4, 8])]

# ---- ETH Euler cluster (used only when EXECUTION_TARGET = "euler" in the notebook) ----
# The notebook always runs on the MacBook. On Euler, the login node is used only for file transfer and
# Slurm commands; all ED/DMRG work runs in Slurm array tasks on compute nodes (euler.py).
# Values that are not known here are None / empty: set them before preparing a submission.
# Slurm options left at None are omitted from the batch script (then the cluster defaults apply).
EULER_LOGIN       = 'vpagni@euler.ethz.ch'   # login: ssh vpagni@euler.ethz.ch
EULER_PROJECT_DIR = '/cluster/home/vpagni/pw2_quantum_fss'    # absolute path of this project folder on Euler (required)
EULER_PYTHON      = 'python3'                # interpreter on the compute node after EULER_SETUP
EULER_SETUP       = ['module load stack/2025-06 gcc/12.2.0 python/3.13.0',
                            'source $HOME/venvs/pw2/bin/activate']      # shell lines run on the compute node before Python (module loads, venv ...)
SLURM_ACCOUNT     = None    # --account
SLURM_PARTITION   = None    # --partition
SLURM_CPUS        = 4    # --cpus-per-task (also sets the BLAS/OpenMP thread count)
SLURM_MEM_PER_CPU = '2G'    # --mem-per-cpu, e.g. '4G'
SLURM_TIME        = '4:00:00'    # --time, e.g. '24:00:00' (per array task, i.e. per alpha)
SLURM_EXTRA       = []      # further lines, e.g. ['#SBATCH --mail-type=END']