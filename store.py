"""Results store: one file per (method, system size, alpha).

    results/dmrg/N032/alpha+1.300.jsonl     one JSON line per field point
    results/ed/N016/alpha-0.250.jsonl

Every computed point is kept. A point counts as done when the file already holds the same field
(relative tolerance 1e-9) computed with at least the requested bond dimension, so nothing is ever
recomputed, and raising chi recomputes only what needs the larger chi. When a field appears more
than once, the reader keeps the entry with the largest chi.
Files can be copied between machines and merged freely (e.g. N=64 runs from a laptop)."""
import os, glob, json, numpy as np

ROOT = 'results'
_TOL = 1e-9

def path(kind, N, alpha):
    return os.path.join(ROOT, kind, f'N{N:03d}', f'alpha{alpha:+.3f}.jsonl')

def read(kind, N, alpha):
    """All valid rows of one file (rows with an 'error' field are skipped)."""
    p = path(kind, N, alpha)
    if not os.path.exists(p): return []
    rows = []
    for line in open(p):
        try: d = json.loads(line)
        except Exception: continue            # an interrupted write leaves at most one broken line
        if 'error' not in d: rows.append(d)
    return rows

def append(kind, rec):
    p = path(kind, rec['N'], rec['alpha']); os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'a') as f: f.write(json.dumps(rec) + '\n')

def _chi(d):
    return d.get('chi') or np.inf             # ED rows: exact (no chi)

def has(kind, N, alpha, h, chi=None, rows=None):
    """True if (N, alpha, h) is stored with bond dimension >= chi."""
    rows = read(kind, N, alpha) if rows is None else rows
    return any(abs(d['h']/h - 1) < _TOL and _chi(d) >= (chi or 0) for d in rows)

def best(rows):
    """One row per field: the one with the largest chi."""
    out = {}
    for d in rows:
        k = round(d['h'], 12)
        if k not in out or _chi(d) > _chi(out[k]): out[k] = d
    return [out[k] for k in sorted(out)]

def entries(kind=None):
    """(kind, N, alpha) for every stored file."""
    out = []
    for p in glob.glob(os.path.join(ROOT, kind or '*', 'N*', 'alpha*.jsonl')):
        k, n, a = p.split(os.sep)[-3:]
        out.append((k, int(n[1:]), float(a[5:-6])))
    return sorted(out)

def inventory():
    """Print the number of stored field points per alpha and size."""
    e = entries(); Ns = sorted({(k, N) for k, N, _ in e}); alphas = sorted({a for _, _, a in e})
    print(f'{"alpha":>7} ' + ' '.join(f'{k[:4]}{N:>4}' for k, N in Ns))
    for a in alphas:
        print(f'{a:>7.3f} ' + ' '.join(f'{len(best(read(k, N, a))) or "-":>8}' for k, N in Ns))

def migrate(files):
    """Import rows from old flat files (ed.jsonl, dmrg_N32.jsonl, ...), skipping points already stored."""
    n = 0
    for f in files:
        if not os.path.exists(f): continue
        for line in open(f):
            try: d = json.loads(line)
            except Exception: continue
            if 'error' in d or 'U' not in d: continue
            kind = 'ed' if d.get('src') == 'ED' else 'dmrg'
            if not has(kind, d['N'], d['alpha'], d['h'], d.get('chi')):
                append(kind, d); n += 1
    print(f'migrated {n} points')
