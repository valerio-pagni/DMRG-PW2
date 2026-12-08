PW2 TFIM - QUANTUM FINITE-SIZE SCALING OF z AND nu
==================================================

INSTALL (once)
  python3 -m pip install numpy scipy matplotlib physics-tenpy jupyter
  (add --break-system-packages if your Python refuses)

RUN
  Put all files in one folder, open PW2_quantum_FSS.ipynb there, run all.
  Settings: the notebook's settings cell (alphas, DMRG sizes, fit settings); defaults and bond dimensions
  in config.py. Sizes must be run in increasing order.

EXECUTION TARGET (first code cell of the notebook)
  EXECUTION_TARGET = "macbook"   default: everything is computed locally, as before.
  EXECUTION_TARGET = "euler"     ETH Euler via Slurm. The notebook still runs on the MacBook; it only writes
     euler/tasks.json and euler/pw2_fss.sbatch (euler.py) and prints the manual commands:
       rsync project -> Euler,  ssh vpagni@euler.ethz.ch,  sbatch euler/pw2_fss.sbatch,  squeue -u vpagni,
       rsync results/ back.  Then rerun the analysis sections 4-5.
     One Slurm array task per alpha runs the ED scan and all DMRG sizes for that alpha on a compute node
     (python3 euler.py run euler/tasks.json INDEX), using ed.scan, fss.make_jobs, worker.py, fss.make_refine_jobs.
     The login node is used only for file transfer and Slurm commands.
     Required before use: config.EULER_PROJECT_DIR. Not known in advance and therefore None/empty by default
     (set in the notebook's Euler cell or config.py): EULER_SETUP (modules / Python environment providing numpy,
     scipy, matplotlib, physics-tenpy), SLURM_ACCOUNT, SLURM_PARTITION, SLURM_CPUS, SLURM_MEM_PER_CPU, SLURM_TIME.
     Slurm options left at None are omitted from the script (cluster defaults apply).
     Optional: config.EULER_AUTO = True lets the notebook run these steps itself (needs password-free SSH):
       euler.push() (ssh mkdir + rsync), euler.submit() (ssh ... sbatch), euler.status() (squeue),
       euler.wait() (polls squeue), euler.pull() (rsync results back). Each accepts dry_run=True to only print.

RESULTS STORE (store.py)
  One file per method, size and alpha:  results/dmrg/N064/alpha-1.250.jsonl, results/ed/N016/alpha+0.500.jsonl
  (one JSON line per field point: h, E0, gap, U, m2, chi, S_max, truncation error, time).
  A point is never recomputed: it counts as done if its file holds the same field with a bond dimension
  >= the requested one (raising chi recomputes only what needs it; the analysis uses the largest chi).
  Files from different machines can be copied into results/ and are merged automatically.
  store.inventory() prints how many points are stored per alpha and size.
  results/extreme.json: ED crossings at alpha = -6, -10, -20.
  Shipped data: all 24 sweep alphas (-4 ... 4) up to N=32, N=64 for alpha=-3,-4, and the ED-only
  points at alpha=-6,-10,-20. Adding N=64 for the whole sweep takes a few hours on a laptop.

FILES
  PW2_quantum_FSS.ipynb   the pipeline and all plots (displayed inline)
  notes_ultrametric_maxslope.pdf/.tex   dimer-decimation RG and max-slope estimators
  config.py      alpha lists, sizes, chi, field windows, fit settings, extreme alphas
  pw2.py         PW2 coupling matrix (verified); test_pw2.py its regression test
  ed.py          parity-resolved exact diagonalisation; field windows; crossings at extreme alpha
  dmrg_pw2.py    TeNPy DMRG: parity sectors (gap = two ground states), minimal exact MPO,
                 Monna ordering for alpha<0, Binder cumulant via the MPO of M^2
  worker.py      DMRG worker (python3 worker.py JOBS.json): skips stored points, warm starts
  euler.py       Euler/Slurm support: writes the task list and sbatch script, prints the manual commands;
                 'python3 euler.py run TASKS INDEX' is what a compute node executes
  build_nb.py    generates PW2_quantum_FSS.ipynb (python3 build_nb.py); edit this, not the notebook
  fss.py         pair crossings; crossing and max-slope estimators of 1/nu and z; refinement;
                 targets (FRG, local Ising, Q-FSS, dimer RG); fit y_inf + c N^-omega; table
  frg_data.py    FRG reference curves (interpolated through the raw points, joined to mean field)
  plots.py       Binder/gap diagnostics, pair scaling with fits, overview vs FRG, ultrametric RG test
                 (python3 plots.py saves the overview as pw2_quantum_fss.png/.pdf)
  store.py       results store (one file per method, size and alpha)
  results/       all computed data; exponents.json: the latest analysis
