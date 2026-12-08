"""Finite-size scaling analysis from consecutive size pairs (N, 2N).

For each pair, with U(g) the Binder cumulant and Delta(g) the gap:
  g_c(N,2N)      crossing  U_N(g) = U_2N(g)
  1/nu_eff       = log[ U'_2N(g_c) / U'_N(g_c) ] / log 2        (U' = dU/dg, scales as N^{1/nu})
  z_eff          = log[ Delta_N(g_c) / Delta_2N(g_c) ] / log 2    (Delta ~ N^{-z})
The largest pair is the best estimate; the drift between pairs shows how far from asymptotia we are.
Also provides the DMRG field windows, centred on the latest crossing."""
import json, glob, numpy as np
from scipy.interpolate import CubicSpline
import config, store

def load():
    """data[alpha][N] = dict of arrays (h, U, gap, Smax, trunc), sorted in h, from the results store
    (ED and DMRG; per field the entry with the largest chi, ED counting as exact)."""
    rows = {}
    for kind, N, a in store.entries():
        rows.setdefault((a, N), []).extend(store.read(kind, N, a))
    data = {}
    for (a, N), rs in rows.items():
        rs = [d for d in store.best(rs) if 'U' in d]
        if not rs: continue
        data.setdefault(a, {})[N] = {k: np.array([d.get(k, np.nan) for d in rs], float)
                                     for k in ['h', 'U', 'gap', 'Smax', 'trunc']}
    return data

def _spl(x, y):
    m = np.isfinite(y); return CubicSpline(x[m], y[m]) if m.sum() >= 4 else None

def crossing(d1, d2, guess=None):
    """Crossing of U between two sizes inside the common h-range (the one nearest to guess)."""
    s1, s2 = _spl(d1['h'], d1['U']), _spl(d2['h'], d2['U'])
    if s1 is None or s2 is None: return np.nan
    lo, hi = max(d1['h'].min(), d2['h'].min()), min(d1['h'].max(), d2['h'].max())
    if hi <= lo: return np.nan
    hh = np.linspace(lo, hi, 4000); df = s2(hh) - s1(hh)
    k = np.where(np.diff(np.sign(df)) != 0)[0]
    if not len(k): return np.nan
    roots = hh[k] - df[k]*(hh[k+1]-hh[k])/(df[k+1]-df[k])
    ref = guess if guess is not None else 0.5*(lo+hi)
    return float(roots[np.argmin(np.abs(roots - ref))])

def _local(d, key, g, log=False, coeffs=False):
    """Value and derivative of d[key] at g from a degree-FIT_DEG polynomial fit to the points with
    |h/g - 1| <= FIT_REL, if there are at least FIT_MIN_PTS of them; else a cubic spline of all points."""
    y = np.log(np.where(d[key] > 0, d[key], np.nan)) if log else d[key]
    m = np.isfinite(y) & (np.abs(d['h']/g - 1) <= config.FIT_REL)
    if m.sum() >= config.FIT_MIN_PTS:
        c = np.polyfit(d['h'][m] - g, y[m], min(config.FIT_DEG, m.sum() - 1))
        return c if coeffs else (c[-1], c[-2])
    if coeffs: return None
    sp = _spl(d['h'], y)
    return (float(sp(g)), float(sp(g, 1))) if sp is not None else (np.nan, np.nan)

def max_slope(d):
    """(max |dU/dh|, h_max) from a cubic spline of all points; nan if the maximum sits at the edge of the scan.
    max |dU/dh| ~ N^{1/nu}, and h_max(N) - g_c ~ N^{-1/nu} is a pseudo-critical point at fixed scaling variable."""
    sp = _spl(d['h'], d['U'])
    if sp is None: return np.nan, np.nan
    hh = np.linspace(d['h'].min(), d['h'].max(), 4000); s = np.abs(sp(hh, 1)); k = np.argmax(s)
    return (float(s[k]), float(hh[k])) if 0 < k < len(hh) - 1 else (np.nan, np.nan)

def _gap_at(d, h):
    sp = _spl(d['h'], np.log(np.where(d['gap'] > 0, d['gap'], np.nan)))
    return float(sp(h)) if (sp is not None and np.isfinite(h)) else np.nan

def pairs(data, a):
    """Effective exponents for every consecutive pair (N, 2N) available for alpha."""
    out = []; Ns = sorted(data.get(a, {})); guess = None
    for N in Ns:
        if 2*N not in data[a]: continue
        d1, d2 = data[a][N], data[a][2*N]
        g = crossing(d1, d2, guess)
        if not np.isfinite(g): out.append(dict(N=N, gc=np.nan)); continue
        for _ in range(3):              # refine the crossing with the local fits (Newton steps)
            (u1, s1), (u2, s2) = _local(d1, 'U', g), _local(d2, 'U', g)
            if s2 != s1: g = g - (u2 - u1)/(s2 - s1)
        guess = g; r = dict(N=N, gc=float(g))
        s1, s2 = _local(d1, 'U', g)[1], _local(d2, 'U', g)[1]
        r['inv_nu'] = float(np.log(s2/s1)/np.log(2)) if s1*s2 > 0 else np.nan
        (s1m, h1m), (s2m, h2m) = max_slope(d1), max_slope(d2)
        r['inv_nu_max'] = float(np.log(s2m/s1m)/np.log(2)) if np.isfinite(s1m*s2m) else np.nan
        r['z_max'] = float((_gap_at(d1, h1m) - _gap_at(d2, h2m))/np.log(2))   # gap at each size's h_max
        l1, l2 = _local(d1, 'gap', g, log=True)[0], _local(d2, 'gap', g, log=True)[0]
        r['z'] = float((l1 - l2)/np.log(2))
        sm = _spl(d2['h'], d2['Smax'])
        r['Smax'] = float(sm(g)) if sm is not None else np.nan
        r['trunc'] = float(np.nanmax(d2['trunc'])) if np.isfinite(d2['trunc']).any() else np.nan
        r['refined'] = bool(all((np.abs(d['h']/g - 1) <= config.FIT_REL).sum() >= config.FIT_MIN_PTS for d in (d1, d2)))
        r['in_window'] = bool(d2['h'].min() < g < d2['h'].max())
        out.append(r)
    return out

def target(a):
    """What the pair exponents (1/nu, z) should converge to. |alpha| >= 2/3: the FRG values (local Ising beyond
    the FRG range). Mean-field region |alpha| < 2/3: the bulk exponents are Gaussian (1/nu=|a|, z=|a|/2), but
    above the upper critical dimension the dangerously irrelevant phi^4 coupling changes finite-size scaling
    (Q-FSS): the finite-N pair exponents are then predicted to approach 2/3 and 1/3 for every alpha."""
    if a < -2: return (1.0, abs(a) - 1)          # dimer-decimation RG (controlled for alpha << -2)
    return (2/3, 1/3) if abs(a) < 2/3 else frg_ref(a)[::-1]

def extrapolate(ps, key, npairs=None):
    """Least-squares fit y(N) = y_inf + c N^-omega to the pair values (N = larger size of the pair), using the
    npairs largest pairs (default config.EXTRAP_PAIRS; None = all). Needs >= 3 pairs.
    Returns dict(y_inf, omega, c, N, y) or None."""
    from scipy.optimize import curve_fit
    npairs = npairs or config.EXTRAP_PAIRS
    pts = [(2*p['N'], p[key]) for p in ps if np.isfinite(p.get(key, np.nan))]
    if npairs: pts = pts[-npairs:]
    if len(pts) < 3: return None
    N, y = np.array(pts, float).T
    dy = np.abs(np.diff(y))
    if np.any(dy[1:] > dy[:-1]): return None        # increments must shrink (converging sequence)
    f = lambda N, yi, c, w: yi + c*N**(-w)
    try:
        p, _ = curve_fit(f, N, y, p0=[y[-1], (y[0]-y[-1])*N[0]**0.5, 0.5],
                         bounds=([-np.inf, -np.inf, 0.01], [np.inf, np.inf, 5]), maxfev=20000)
    except Exception:
        return None
    if not 0.02 < p[2] < 4.9: return None          # omega at its bounds: the values do not converge yet
    return dict(y_inf=float(p[0]), c=float(p[1]), omega=float(p[2]), N=N, y=y,
                reliable=bool(p[2] >= config.EXTRAP_MIN_OMEGA))

def gc_estimate(data, a):
    """Latest pair crossing; fallback: where U of the largest size falls to 1/3."""
    ps = [p for p in pairs(data, a) if np.isfinite(p['gc'])]
    if ps: return ps[-1]['gc']
    N = max(data[a]); d = data[a][N]; i = np.where(d['U'] <= 1/3)[0]
    return float(d['h'][i[0]]) if len(i) else float(np.median(d['h']))

def make_jobs(N, alphas, out=None, gap=True, npts=None, chi=None):
    """DMRG jobs for size N: npts fields in g_est*(1 -/+ REL_WIDTH[N]); g_est from smaller sizes.
    Sizes must therefore be run in increasing order."""
    data = load(); jobs = []
    for a in alphas:
        small = {M: d for M, d in data.get(a, {}).items() if M < N}   # only sizes below N
        if not small: print(f'alpha={a}: no smaller-size data, skipped'); continue
        if N in data[a] and len(data[a][N]['h']) >= (npts or config.NPTS): continue   # already scanned
        g = gc_estimate({a: small}, a); w = config.REL_WIDTH.get(N, 0.1)
        for h in np.linspace(g*(1-w), g*(1+w), npts or config.NPTS):
            jobs.append(dict(N=N, alpha=a, h=float(h), chi=chi or config.CHI[N], gap=gap))
    if out: json.dump(jobs, open(out, 'w'))
    return jobs

def make_refine_jobs(N, alphas, out=None, npts=None, rel=None, chi=None):
    """Extra points within +-rel around the (N/2, N) crossing and around each size's maximum slope of U (if not
    already dense there), for both sizes. ED sizes are computed
    here directly (stored in results/ed/); DMRG jobs are returned / written to out."""
    import ed
    data = load(); jobs = []
    for a in alphas:
        if a not in data or N not in data[a] or N//2 not in data[a]: continue
        g = crossing(data[a][N//2], data[a][N])
        if not np.isfinite(g): print(f'alpha={a}: no crossing ({N//2},{N}), not refined'); continue
        npts = npts or config.REFINE_NPTS; rel = rel or config.REFINE_REL
        for M in (N//2, N):
            d = data[a][M]; centres = [g, max_slope(d)[1]]          # the crossing and this size's h_max
            hs = []
            for c in centres:
                if not np.isfinite(c): continue
                if (np.abs(d['h']/c - 1) <= config.FIT_REL).sum() >= config.FIT_MIN_PTS: continue   # dense already
                hs += list(c*(1 + np.linspace(-rel, rel, npts)))
            if not hs: continue
            if M in config.ED_SIZES:
                for h in hs:
                    if not store.has('ed', M, a, h):
                        store.append('ed', dict(N=M, alpha=a, h=float(h), **ed.solve(M, a, h), src='ED'))
            else:
                jobs += [dict(N=M, alpha=a, h=float(h), chi=chi or config.CHI[M], gap=True) for h in hs]
    if out: json.dump(jobs, open(out, 'w'))
    return jobs

def summary(alphas=None, out='exponents.json'):
    data = load(); res = {}
    for a in sorted(alphas or data):
        if a in data: res[str(a)] = pairs(data, a)
    json.dump(res, open(out, 'w'), indent=1)
    return res

def frg_ref(a):
    """FRG (z, 1/nu); beyond the tabulated range (alpha > 1.75) the local Ising values z = nu = 1."""
    import frg_data as FR
    if a < -2: return (np.nan, np.nan)            # beyond the FRG data (FRG: no fixed point below ~ -2.25)
    return (1.0, 1.0) if a > 1.75 else FR.frg_at(a)

def hc_rg(a):
    """Dimer-decimation prediction for the critical field on the ultrametric side: h_c/J = sqrt(2) 4^alpha."""
    return np.sqrt(2)*4.0**a

def extreme_scan(cases=None, out='results/extreme.json', compute=True):
    """ED crossings and max-slope exponents for config.EXTREME, in a window around the RG prediction;
    cached in `out` (computed once). compute=False only reads the cache (missing alphas are reported)."""
    import os, ed
    os.makedirs(os.path.dirname(out), exist_ok=True)
    res = json.load(open(out)) if os.path.exists(out) else {}
    for a, sizes in (cases or config.EXTREME):
        if str(a) in res: continue
        if not compute: print(f'alpha={a}: not in {out} yet (computed by the Euler batch)'); continue
        hc = hc_rg(a); res[str(a)] = ed.pair_crossings(a, sizes, hc/4, 100*hc, ngrid=200)
        json.dump(res, open(out, 'w'), indent=1); print(f'alpha={a}: done', flush=True)
    return {float(k): v for k, v in res.items()}

def d_s(a):
    """Spectral dimension: 2/|alpha|, except 1 for alpha > 2 (local regime)."""
    return 1.0 if a > 2 else 2/abs(a)

def table(res):
    print(f'{"alpha":>6} {"d_s":>5} {"pair":>8} {"g_c":>9} {"1/nu":>7} {"1/nu_m":>7} {"z":>7} {"z_m":>7} | {"target 1/nu":>11} {"target z":>8} | '
          f'{"S_max":>6} {"trunc":>8}')
    for a, ps in res.items():
        a = float(a); ds = d_s(a); tiv, tz = target(a)
        for p in ps:
            flag = ('' if p.get('in_window', True) else ' outside window') + ('' if p.get('refined', True) else ' coarse')
            print(f'{a:>6} {ds:>5.2f} {p["N"]:>3}-{2*p["N"]:<4} {p["gc"]:>9.5f} {p.get("inv_nu", np.nan):>7.3f} '
                  f'{p.get("inv_nu_max", np.nan):>7.3f} {p.get("z", np.nan):>7.3f} {p.get("z_max", np.nan):>7.3f} | {tiv:>11.3f} {tz:>8.3f} | '
                  f'{p.get("Smax", np.nan):>6.3f} {p.get("trunc", np.nan):>8.1e}{flag}')
        for key in ['inv_nu', 'inv_nu_max', 'z', 'z_max']:
            n = sum(np.isfinite(p.get(key, np.nan)) for p in ps)
            if n < 3: continue
            e = extrapolate(ps, key)
            print(f'{"":>15} {key}: ' + (f'extrapolated {e["y_inf"]:.3f} (omega = {e["omega"]:.2f}, {len(e["N"])} pairs)'
                                         + ('' if e['reliable'] else '  [omega too small: unreliable]')
                                         if e else f'no convergent fit y_inf + c N^-omega ({n} pairs)'))
    print('1/nu, z: slope of U and gap at the pair crossing.  1/nu_m, z_m: maximum slope of U, and the gap at each')
    print('size\'s own maximum-slope field (no g_c needed; better when U crosses on the ordered plateau).')
    print('target: FRG (local Ising for alpha > 1.75; dimer RG 1/nu = 1, z = |alpha|-1 for alpha < -2);')
    print('        for |alpha| < 2/3 the Q-FSS prediction for the finite-N pair values (2/3, 1/3).')

if __name__ == '__main__':
    table(summary())
