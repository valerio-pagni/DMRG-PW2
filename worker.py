"""Resumable DMRG worker.  usage: python3 worker.py JOBS.json
Each job: dict(N, alpha, h, chi, gap). Results go to results/dmrg/N{N}/alpha{alpha}.jsonl (store.py).
A job is skipped if that file already holds the same field with bond dimension >= chi.
Jobs run in h-order per (N, alpha), warm-started from the previous field."""
import sys, json, time
import dmrg_pw2 as D, store
jobs = json.load(open(sys.argv[1]))
rows = {}
def stored(j):
    k = (j['N'], j['alpha'])
    if k not in rows: rows[k] = store.read('dmrg', *k)
    return store.has('dmrg', j['N'], j['alpha'], j['h'], j['chi'], rows=rows[k])
todo = [j for j in jobs if not stored(j)]
print(f'{len(todo)} of {len(jobs)} points to compute', flush=True)
warm = {}
for j in sorted(todo, key=lambda j: (j['N'], j['alpha'], j['h'])):
    t = time.time(); key = (j['N'], j['alpha'])
    try:
        rec, warm[key] = D.point(j['N'], j['alpha'], j['h'], j['chi'], j.get('gap', True), warm.get(key))
    except Exception as e:
        rec = dict(N=j['N'], alpha=j['alpha'], h=j['h'], chi=j['chi'], error=str(e)[:200])
    rec['t'] = round(time.time() - t, 1); store.append('dmrg', rec)
    print(f"N={j['N']} alpha={j['alpha']:+.2f} h={j['h']:.5g}  U={rec.get('U', float('nan')):.4f}  "
          f"gap={rec.get('gap', float('nan')):.4g}  trunc={rec.get('trunc', float('nan')):.1e}  {rec['t']}s", flush=True)
