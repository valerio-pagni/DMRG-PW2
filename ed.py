"""Exact diagonalisation of the PW2 TFIM, H = -sum_{i<j} J_ij Sz_i Sz_j - h sum_i Sx_i (S = sigma/2).
Returns E0, the gap E1-E0 (lowest excitation = Z2-odd order-parameter mode), Binder U and m^2."""
import os, json, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
import pw2

def couplings(N, alpha):
    row = pw2.pw2_first_row(N, alpha, 1.0, "paper", 1.0)
    return row[(np.arange(N)[None, :] - np.arange(N)[:, None]) % N]

_cache = {}
def _parts(N, alpha):
    """Parity-resolved blocks. P = prod sigma^x maps |k> to |k^mask>; basis |r,+-> = (|r> +- |r^mask>)/sqrt2 with
    r < 2^(N-1). The Ising energy and M^2, M^4 are P-even and equal on r and r^mask, so they are diagonal;
    X = sum_i Sx_i acts within each sector, with a sign -1 in the odd sector when the top bit is flipped."""
    if (N, alpha) not in _cache:
        J = couplings(N, alpha); half = 1 << (N - 1); r = np.arange(half); mask = (1 << N) - 1
        s = 1 - 2*((r[:, None] >> np.arange(N)[None, :]) & 1)          # sigma^z = +-1
        Ezz = -0.25*np.einsum('ki,ij,kj->k', s, np.triu(J, 1), s)
        X = {}
        for sign in (+1, -1):
            rows, vals = [], []
            for i in range(N):
                k2 = r ^ (1 << i)
                if i == N - 1: rows.append(k2 ^ mask); vals.append(0.5*sign*np.ones(half))
                else:          rows.append(k2);        vals.append(0.5*np.ones(half))
            X[sign] = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.tile(r, N))), shape=(half, half))
        _cache.clear(); _cache[(N, alpha)] = (sp.diags(Ezz), X, 0.5*s.sum(1))
    return _cache[(N, alpha)]

def _lowest(H, N):
    if N <= 9:
        w, v = np.linalg.eigh(H.toarray()); return w[0], v[:, 0]
    w, v = eigsh(H, k=1, which='SA', tol=1e-14); return w[0], v[:, 0]

def solve(N, alpha, h):
    """E0 (even sector), gap = E0(odd) - E0(even), Binder U and m^2 of the ground state."""
    D, X, M = _parts(N, alpha)
    E0, v = _lowest(D - h*X[+1], N); E1, _ = _lowest(D - h*X[-1], N)
    p = np.abs(v)**2; M2 = p @ M**2; M4 = p @ M**4
    return dict(E0=float(E0), gap=float(E1 - E0), U=float(1 - M4/(3*M2**2)), m2=float(4*M2/N**2))

def window(alpha, npts):
    """Field window from N=8: around the point where U falls to 1/3 (factor 2.5 each side)."""
    hs = np.geomspace(1e-16, 1e2, 400); U = np.array([solve(8, alpha, h)['U'] for h in hs])
    i = np.where((U[:-1] > 1/3) & (U[1:] <= 1/3))[0]
    if not len(i): return None
    hstar = hs[i[0]]
    return np.geomspace(hstar/2.5, 2.5*hstar, npts)

def scan(alphas, sizes=(8, 16), npts=41):
    """Field scans for each alpha and size, stored in results/ed/N{N}/alpha{alpha}.jsonl (store.py).
    An (alpha, N) that already has a file is skipped."""
    import store
    for a in alphas:
        hs = None
        for N in sizes:
            if store.read('ed', N, a): continue
            hs = window(a, npts) if hs is None else hs
            if hs is None: print(f'alpha={a}: no transition found at N=8'); break
            for h in hs: store.append('ed', dict(N=N, alpha=a, h=float(h), **solve(N, a, h), src='ED'))
            print(f'ED alpha={a:+.2f} N={N} done (h in [{hs[0]:.3g}, {hs[-1]:.3g}])', flush=True)

def pair_crossings(alpha, sizes, lo, hi, ngrid=120):
    """Very negative alpha (ED only): for each pair (N, 2N) of `sizes`, the Binder crossing g_c (root finding),
    the max-slope estimators 1/nu_m = log2(s_2N/s_N) and z_m = log2(gap_N/gap_2N), with s = max |dU/dh| and the
    gaps taken at each size's own maximum-slope field. The window [lo, hi] must contain the transition.
    Double precision limits this to N <= 8 at alpha = -20 (couplings spanning > 16 decades)."""
    from scipy.optimize import brentq
    hs = np.geomspace(lo, hi, ngrid); U = {N: np.array([solve(N, alpha, h)['U'] for h in hs]) for N in sizes}
    smax = {}
    for N in sizes:                                   # maximum slope, refined by a parabola through 3 points
        d = np.abs(np.gradient(U[N], hs)); k = int(np.clip(np.argmax(d), 1, ngrid - 2))
        x, y = hs[k-1:k+2], d[k-1:k+2]; c = np.polyfit(x, y, 2)
        hm = -c[1]/(2*c[0]) if c[0] < 0 else hs[k]; smax[N] = (float(np.polyval(c, hm)), float(hm))
    out = []
    for N in sizes[:-1]:
        f = lambda h: solve(2*N, alpha, h)['U'] - solve(N, alpha, h)['U']
        v = U[2*N] - U[N]; k = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
        g = brentq(f, hs[k[0]], hs[k[0]+1], xtol=1e-14*hs[k[0]], rtol=1e-12) if len(k) else np.nan
        (s1, h1), (s2, h2) = smax[N], smax[2*N]; g1, g2 = solve(N, alpha, h1)['gap'], solve(2*N, alpha, h2)['gap']
        out.append(dict(N=N, gc=g, U=solve(N, alpha, g)['U'] if np.isfinite(g) else np.nan,
                        inv_nu_max=float(np.log2(s2/s1)),
                        z_max=float(np.log2(g1/g2)) if g1 > 0 and g2 > 0 else np.nan))
    return out
