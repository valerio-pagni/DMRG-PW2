import nbformat as nbf
nb = nbf.v4.new_notebook(); c = []
def md(s): c.append(nbf.v4.new_markdown_cell(s))
def co(s): c.append(nbf.v4.new_code_cell(s))

md(r"""# PW2 transverse-field Ising model: quantum finite-size scaling of $z$ and $\nu$

$$H=-\sum_{i<j}J^{\rm PW2}_{ij}\,\hat S^z_i\hat S^z_j-h\sum_i\hat S^x_i,\qquad
J^{\rm PW2}_{ij}=\mathcal N_\alpha J\sum_{n=0}^{L-1}\delta_{|i-j|,2^n}\,2^{-\alpha n},\qquad N=2^L,\ \hat S=\hat\sigma/2 .$$

**Goal.** Measure the dynamical exponent $z(\alpha)$ and the correlation-length exponent $\nu(\alpha)$ by finite-size
scaling and compare them with the FRG predictions, from the local regime ($\alpha>2$) through the long-range and
mean-field regions to the ultrametric side ($\alpha<0$). The control parameter is $g=h/J$; the chain length $N$ is the
length scale (spectral dimension $d_s=2/|\alpha|$ for $|\alpha|<2$).

**Contents**
1. Observables and estimators (definitions)
2. Exact diagonalisation, $N=8,16$
3. DMRG: method checks and field scans, $N=32,64,\dots$
4. Exponents: table, overview figure, diagnostics per α
5. The ultrametric limit: test of the dimer-decimation RG
6. How to read the results

**Execution target.** `EXECUTION_TARGET` at the top of the first code cell selects where the expensive work runs:
`"macbook"` (default) computes on this machine, exactly as before; `"euler"` prepares a Slurm array job for ETH's
Euler cluster (`euler.py`, settings in the Euler cell below) and prints the manual commands to copy the project,
submit, monitor and copy the results back. Nothing is transferred or submitted by the notebook itself. Sections 4
and 5 (analysis) are the same in both modes.

**Running.** Top to bottom. Results are stored in one file per method, system size and α,
`results/{ed,dmrg}/N032/alpha+1.300.jsonl` (one line per field point). Nothing is computed twice: a point counts as
done when its file holds the same field at a bond dimension at least as large, so the notebook can be interrupted and
rerun at any time, and files from different machines can simply be copied into `results/`.
Field windows are chosen automatically (each DMRG size scans around the crossing of the two previous sizes), so
sizes must be run in increasing order. The shipped data contain all α up to $N=32$; adding $N=64$ for the full
sweep takes a few hours on a laptop. Plots are displayed, not saved.""")

md(r"""## 0. Setup and settings""")
co(r"""EXECUTION_TARGET = "macbook"  # "macbook" or "euler"
assert EXECUTION_TARGET in ("macbook", "euler")

import os, sys, json, subprocess, warnings, numpy as np
warnings.filterwarnings('ignore')
import config, ed, fss, plots
import dmrg_pw2 as D

def run(*cmd):
    '''Run a pipeline script and stream its output into the notebook.'''
    p = subprocess.Popen([sys.executable, *cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout: print(line, end='', flush=True)
    if p.wait(): raise RuntimeError(f'{cmd[0]} failed')

run('test_pw2.py')          # regression test of the PW2 coupling matrix""")
co(r"""ALPHAS     = config.SWEEP_ALPHAS     # -4 ... 4 (24 values); config.DEMO_ALPHAS = [0.5, 1.3, -1.3] for a quick run
DMRG_SIZES = [32, 64]                # sizes beyond ED, in increasing order; add 128 for selected alphas
SHOW       = [1.25, -1.25, 0.5, -3.0]# alphas with detailed diagnostic plots in section 4

# exponent extraction (defaults in config.py; change here and rerun sections 4-5 only)
config.FIT_REL      = 0.05    # local fits at a crossing use the points with |h/g_c - 1| <= FIT_REL ...
config.FIT_MIN_PTS  = 5       # ... at least this many, otherwise a spline through all points is used
config.FIT_DEG      = 2       # polynomial degree of those local fits
config.REFINE_NPTS  = 5       # points added around each crossing and each maximum slope ...
config.REFINE_REL   = 0.04    # ... within +-REFINE_REL
config.EXTRAP_PAIRS = None    # pairs used in y(N) = y_inf + c N^-omega: None = all, k = the k largest (needs >= 3)
RUN_CHECKS = True             # sections 3a-3c: short DMRG checks, run on this machine in both modes (~2 min)
print('bond dimensions:', config.CHI)
import store; store.inventory()        # stored field points per alpha and size""")

md(r"""**Euler settings** (used only if `EXECUTION_TARGET == "euler"`). The values come from the Euler section of
`config.py`; set them there (restart the kernel after editing `config.py`), or override single values below by
uncommenting a line. `EULER_PROJECT_DIR` is required. Slurm options left at `None` are omitted from the batch script,
so the cluster defaults apply. Each array task computes one α for all requested sizes, so `SLURM_TIME` is the time
for one α. The cell prints the values in use.""")
co(r"""# optional overrides of config.py (uncomment to use):
# config.EULER_PROJECT_DIR = '/cluster/home/vpagni/pw2_quantum_fss'
# config.EULER_SETUP       = ['module load stack/2025-06 <PYTHON_MODULE>', 'source $HOME/venvs/pw2/bin/activate']
# config.SLURM_CPUS, config.SLURM_MEM_PER_CPU, config.SLURM_TIME = 1, '2G', '4:00:00'
# config.EULER_AUTO = True        # the notebook uploads, submits, checks and downloads itself (password-free SSH)
# config.EULER_RSYNC = '/opt/homebrew/bin/rsync'   # if the macOS rsync lacks an option
if EXECUTION_TARGET == "euler":
    import euler
    for k in ['EULER_LOGIN', 'EULER_PROJECT_DIR', 'EULER_PYTHON', 'EULER_SETUP', 'SLURM_ACCOUNT', 'SLURM_PARTITION',
              'SLURM_CPUS', 'SLURM_MEM_PER_CPU', 'SLURM_TIME', 'SLURM_EXTRA', 'EULER_AUTO', 'EULER_RSYNC']:
        print(f'{k:18s} = {getattr(config, k, None)!r}')""")

md(r"""## 1. Observables and estimators

**Measured at every field point** (ED and DMRG alike):
- the Binder cumulant $U=1-\langle M^4\rangle/3\langle M^2\rangle^2$ of $M=\sum_i\hat S^z_i$: $U\to2/3$ in the ferromagnet,
  $U\to0$ in the paramagnet;
- the gap $\Delta=E_1-E_0$. $H$ commutes with the parity $P=\prod_i\hat\sigma^x_i$; $E_0$ and $E_1$ are the lowest
  states of the even and odd sectors (the odd one is the order-parameter mode).

**Scaling forms**, with $x=(g-g_c)N^{1/\nu}$ and leading correction exponent $\omega$:
$$U=f(x)+N^{-\omega}f_1(x),\qquad \Delta=N^{-z}\big[f_\Delta(x)+N^{-\omega}f_{\Delta,1}(x)\big].$$

**Two estimators from each pair of sizes $(N,2N)$:**

| | crossing method | max-slope method |
|---|---|---|
| reference point | $g_c(N,2N)$: $U_N=U_{2N}$ | each size's $h_{\max}(N)=\arg\max|\partial_gU_N|$ (fixed $x=x_m$) |
| $1/\nu_{\rm eff}$ | $\log_2\big[\partial_gU_{2N}/\partial_gU_N\big]_{g_c(N,2N)}$ | $\log_2\big[\max|\partial_gU_{2N}|/\max|\partial_gU_N|\big]$ |
| $z_{\rm eff}$ | $\log_2\big[\Delta_N/\Delta_{2N}\big]_{g_c(N,2N)}$ | $\log_2\big[\Delta_N(h_{\max}(N))/\Delta_{2N}(h_{\max}(2N))\big]$ |

Both converge to the same exponents but have different corrections, which in practice come with opposite signs,
so the two estimators bracket the result. Slopes and gaps are read from local fits to refined points around each
crossing and each maximum. With three or more pairs, $y(N)=y_\infty+cN^{-\omega}$ is fitted to each estimator.

**Targets** (what the pair values should converge to):
- $|\alpha|\ge2/3$: FRG; local Ising ($z=\nu=1$) for $\alpha>1.75$; the dimer-decimation RG ($1/\nu=1$, $z=|\alpha|-1$,
  section 5) for $\alpha<-2$.
- $|\alpha|<2/3$ (mean-field): the bulk exponents are Gaussian, $1/\nu=|\alpha|$, $z=|\alpha|/2$. Above the upper critical
  dimension the dangerously irrelevant $\phi^4$ coupling modifies finite-size scaling (Q-FSS): the finite-$N$ pair values
  are predicted to approach $2/3$ and $1/3$ for every α, as in the fully connected model.""")

md(r"""## 2. Exact diagonalisation ($N=8,16$)
Parity-resolved sparse ED. For each α the field window is found from $N=8$ (around the point where $U$ drops to $1/3$);
both sizes are scanned and then refined around their crossing and maxima of the slope. In euler mode this step runs
on the Euler compute nodes, at the start of each α task (section 3d).""")
co(r"""if EXECUTION_TARGET == "macbook":
    ed.scan(ALPHAS, config.ED_SIZES, config.ED_NPTS)
    fss.make_refine_jobs(16, ALPHAS)
else:
    print('euler mode: the ED scans run on the Euler compute nodes (section 3d)')""")

md(r"""## 3. DMRG

**Method** (`dmrg_pw2.py`, TeNPy):
- rotated basis $H=-\sum J_{ij}\hat S^x_i\hat S^x_j-h\sum\hat S^z_i$, where the parity is a conserved charge: $E_0$ and $E_1$
  are two ground-state calculations, one per sector;
- exact MPO with the minimal number of channels ($2+{\rm rank}$ of the coupling block across each cut);
- for α<0 the sites are placed along the MPS in **Monna order** (bit-reversed index), which turns the strongest
  ultrametric bonds (length $N/2$) into nearest neighbours;
- early stopping and warm starts along each field scan (these change no result).

The checks 3a–3c are short and run on this machine in both modes; `RUN_CHECKS = False` skips them.

**3a. DMRG = ED** at $N=16$, at the $(8,16)$ crossing.""")
co(r"""data = fss.load()
for a in ([x for x in ALPHAS if x in data][::4] if RUN_CHECKS else []):
    g = fss.gc_estimate(data, a); r = ed.solve(16, a, g); d, _ = D.point(16, a, g, chi=64)
    print(f'alpha={a:+.2f}  E0 {r["E0"]:.8f} / {d["E0"]:.8f}   gap {r["gap"]:.6e} / {d["gap"]:.6e}'
          f'   U {r["U"]:.6f} / {d["U"]:.6f}   (ED / DMRG)')""")
md(r"""**3b. Monna map** at the critical point of α=−1.25, $N=32$: with it the energy converges at small χ.""")
co(r"""import time
N, a = 32, -1.25; g = fss.gc_estimate(data, a) if a in data else 0.35
for name, perm in ([('natural', None), ('Monna', D.bitrev_perm(N))] if RUN_CHECKS else []):
    for chi in [32, 64, 128]:
        t = time.time(); m = D.PW2TFIM(N, a, g, perm=perm); E0, psi, tr = D.ground(m, N, chi)
        print(f'{name:8s} chi={chi:4d}  E0={E0:.8f}  S_max={max(psi.entanglement_entropy()):.3f}  trunc={tr:.1e}  ({time.time()-t:.0f}s)')""")
md(r"""**3c. Convergence in χ** at $N=32$ for the hardest α of the list (smallest $|\alpha|$): doubling χ should leave
$E_0$, $U$ and $\Delta$ unchanged; otherwise raise `config.CHI`. The same χ is used for every α, so the truncation
error also measures how hard each α is (panel c of the overview figure).""")
co(r"""a = min(ALPHAS, key=abs); g = fss.gc_estimate(data, a) if a in data else None; N = 32
for chi in ([config.CHI[N], 2*config.CHI[N]] if RUN_CHECKS and g else []):
    t = time.time(); d, _ = D.point(N, a, g, chi)
    print(f'alpha={a:+.2f} chi={chi:4d}  E0={d["E0"]:.8f}  U={d["U"]:.5f}  gap={d["gap"]:.5f}  '
          f'trunc={d["trunc"]:.1e}  ({time.time()-t:.0f}s)')""")
md(r"""**3d. Field scans.** For each size: a coarse scan around the latest crossing, then refined points around the new
$(N/2,N)$ crossing and around each size's maximum slope.

- **macbook**: computed here, as before.
- **euler**: `euler.prepare` writes `euler/tasks.json` (one Slurm array task per α, plus one for the extreme-α ED of
  section 5 if it is not stored yet) and `euler/pw2_fss.sbatch`, then prints the manual commands. Each task runs
  sections 2 and 3d for its α on a compute node with the same functions (`ed.scan`, `fss.make_jobs`, `worker.py`,
  `fss.make_refine_jobs`, which need the previous size's results and therefore run inside the task); stored points
  are skipped as usual and each α writes only its own result files. With `EULER_AUTO = False` the notebook transfers
  and submits nothing: run the printed commands in a terminal. With `EULER_AUTO = True` it runs them itself
  (upload with rsync, `sbatch` via ssh on the login node); then use 3e. After the results are back, continue with
  section 4.""")
co(r"""if EXECUTION_TARGET == "macbook":
    for N in DMRG_SIZES:
        fss.make_jobs(N, ALPHAS, out=f'jobs_N{N}.json')
        run('worker.py', f'jobs_N{N}.json')
        fss.make_refine_jobs(N, ALPHAS, out=f'jobs_N{N}_refine.json')
        run('worker.py', f'jobs_N{N}_refine.json')
else:
    stored = json.load(open('results/extreme.json')) if os.path.exists('results/extreme.json') else {}
    euler.prepare(ALPHAS, DMRG_SIZES, extreme=any(str(a) not in stored for a, _ in config.EXTREME))
    if getattr(config, 'EULER_AUTO', False):
        euler.push()           # ssh mkdir -p + rsync of the project (file transfer only)
        euler.submit()         # ssh ... sbatch euler/pw2_fss.sbatch; e.g. euler.submit(array='0') for one test task""")
md(r"""**3e. Euler: status and results** (only with `EXECUTION_TARGET == "euler"` and `EULER_AUTO = True`). `euler.status()`
runs `squeue -u vpagni` on the login node; `euler.pull()` copies `results/` (and the logs) back into this folder.
It can be run at any time, also while jobs are still running: finished points simply appear, and local files that
would be replaced are kept as `<name>.before_euler`. `euler.wait()` blocks until the job has left the queue,
checking every few minutes. Then run section 4.""")
co(r"""if EXECUTION_TARGET == "euler" and getattr(config, 'EULER_AUTO', False):
    euler.status()
    # euler.wait(poll_minutes=5)   # uncomment to block here until the job has finished
    euler.pull()
    store.inventory()""")

md(r"""## 4. Exponents
Table: one line per (α, pair). `1/nu`, `z`: crossing method; `1/nu_m`, `z_m`: max-slope method; `target` as defined
in section 1; $S_{\max}$ and the truncation error refer to the larger size. Extrapolations are printed once three
pairs exist.""")
co(r"""res = fss.summary(ALPHAS); fss.table(res)""")
md(r"""**Overview.** (a) $1/\nu$ and (b) $z$ per pair (dark = larger sizes; circles: crossing method, open squares:
max-slope method; stars: extrapolated) over the FRG curves, the local-Ising and dimer-RG limits and the Q-FSS
values in the mean-field band; (c) DMRG truncation error of the largest size at fixed χ versus $d_s$.""")
co(r"""plots.summary(res)""")
md(r"""**Diagnostics per α** (list `SHOW`). Top: $U(h)$ and $\Delta(h)$ for all sizes, dotted lines at the pair crossings.
Bottom: one zoom per pair; filled points enter the local fits (lines) that give the slopes. Then the pair exponents
versus $1/N$ for both estimators, with the fit $y_\infty+cN^{-\omega}$ once three pairs exist.""")
co(r"""for a in SHOW:
    if a in fss.load():
        plots.binder(a); plots.pair_scaling(a)""")

md(r"""## 5. The ultrametric limit: dimer-decimation RG
For α<0 the bond at distance $N/2$ is the strongest ($K=2^\alpha J$) and each lower level is weaker by $r=2^{\alpha}$.
For $h\ll K$, decimating the strongest bonds pairs the sites into dimers whose aligned states form a new spin-½,
with transverse field $h'=2h^2/K$; the dimers again form a PW2 ring with $N/2$ sites, coupled by $c$ parallel bonds
($c=4$ at the first step, $c=2$ afterwards), so $K'=crK$. With $g=h/K$:
$$g_1=\frac{g_0^2}{2r},\qquad g_{k+1}=\frac{g_k^2}{r}\ (k\ge1),\qquad \text{fixed point } g^*=r .$$
Parameter-free predictions, with corrections of order $r$:
$$h_c=\sqrt2\,4^{\alpha}J,\qquad 1/\nu=1,\qquad z=|\alpha|-1 .$$
The ordered phase therefore exists for every finite α; $h_c$ vanishes only as $\alpha\to-\infty$ (decoupled dimers).
The plot tests this with the DMRG/ED pairs of the sweep ($\alpha\le-1.5$) and ED-only pairs at α=−6, −10, −20.
There the couplings span many decades (at α=−20, $N=16$: $10^{-6}$ to $10^{-24}$), beyond double precision, so
$N\le8$ is used at α=−20.""")
co(r"""extreme = fss.extreme_scan(compute=(EXECUTION_TARGET == "macbook"))   # euler: stored values only
for a, ps in extreme.items():
    for p in ps:
        ex = (f'1/nu_m={p["inv_nu_max"]:.3f}  z_m={p["z_max"]:.3f}  (RG: 1, {abs(a)-1:.0f})' if p['N'] >= 8
              else '(N=4: too small for exponents)')
        print(f'alpha={a:6}  pair ({p["N"]},{2*p["N"]}):  h_c={p["gc"]:.4e}  RG={fss.hc_rg(a):.4e}  ' + ex)
plots.ultrametric(ALPHAS, extreme)""")

md(r"""## 6. How to read the results
- **Trust a value** when the two estimators approach each other with $N$, the crossing and the maxima are refined
  and inside the scanned window (flagged otherwise), and doubling χ changes nothing (3c).
- **Corrections to scaling** decay as $N^{-\omega}$ with $\omega\to0$ at the upper critical dimension ($|\alpha|\to2/3$,
  where $\phi^4$ is marginal; one loop $\omega\simeq3|\alpha|/2-1$), so convergence is slowest just outside the
  mean-field band. The fit in section 4 measures $\omega$ once three pairs exist.
- **Large positive α** ($d_s\to1$): fast convergence to the local-Ising values.
- **Mean-field band**: compare the raw pair values with the Q-FSS values $2/3$, $1/3$. Towards $\alpha\to0$ (fast
  scrambler) the finite-$q$ modes approach the zero mode as $N^{-|\alpha|}$, so the asymptotic regime needs
  $N^{|\alpha|}\gg1$; entanglement and truncation error also grow at fixed χ (panel c).
- **Ultrametric side**: the Monna ordering keeps DMRG cheap. For $\alpha\lesssim-2$ the dimer RG of section 5 takes over;
  the Binder curves then cross close to the ordered plateau ($U^*\to2/3$), where the max-slope estimators are the
  reliable ones.""")

nb['cells'] = c
nb.metadata['kernelspec'] = dict(name='python3', display_name='Python 3', language='python')
nbf.write(nb, 'PW2_quantum_FSS.ipynb'); print('notebook written,', len(c), 'cells')
