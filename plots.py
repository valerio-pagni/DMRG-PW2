"""Inline diagnostic plots for the notebook (displayed, not saved).
  binder(alpha)        U(h) and gap(h) for all sizes; zoom on every pair crossing with the local fits used
  pair_scaling(alpha)  pair exponents vs N with the correction-to-scaling fit y_inf + c N^-omega
  summary(res)         exponents vs alpha over FRG, and DMRG difficulty vs spectral dimension
  ultrametric(...)     test of the dimer-decimation RG for alpha < -1.5 (critical field, z, nu)
python3 plots.py saves the summary figure (pw2_quantum_fss.png/.pdf)."""
import numpy as np
import matplotlib.pyplot as plt
import config, fss, frg_data as FR

def _cols(Ns):
    Ns = sorted(Ns); return {N: plt.cm.viridis(0.9 - 0.8*i/max(1, len(Ns)-1)) for i, N in enumerate(Ns)}

def binder(alpha, data=None):
    data = data or fss.load(); d = data[alpha]; ps = [p for p in fss.pairs(data, alpha) if np.isfinite(p['gc'])]
    cols = _cols(d); nz = max(1, len(ps))
    fig = plt.figure(figsize=(4.2*max(2, nz), 7.2)); gs = fig.add_gridspec(2, max(2, nz))
    a0, a1 = fig.add_subplot(gs[0, :max(2, nz)//2]), fig.add_subplot(gs[0, max(2, nz)//2:])
    for N in sorted(d):
        a0.plot(d[N]['h'], d[N]['U'], 'o-', ms=3, lw=1, color=cols[N], label=f'N={N}')
        a1.semilogy(d[N]['h'], d[N]['gap'], 'o-', ms=3, lw=1, color=cols[N])
    for p in ps:
        for ax in (a0, a1): ax.axvline(p['gc'], color='0.6', ls=':', lw=1)
    a0.set_xlabel('h'); a0.set_ylabel('Binder U'); a0.legend(fontsize=8); a0.set_title(fr'$\alpha={alpha}$: Binder cumulant')
    a1.set_xlabel('h'); a1.set_ylabel(r'gap $\Delta$'); a1.set_title('gap (dotted: pair crossings)')
    for k, p in enumerate(ps):                       # zoom on each crossing with the local fits
        ax = fig.add_subplot(gs[1, k]); g = p['gc']; w = config.FIT_REL
        for N in (p['N'], 2*p['N']):
            dd = d[N]; m = np.abs(dd['h']/g - 1) <= 2.5*w
            ax.plot(dd['h'][m], dd['U'][m], 'o', ms=4, color=cols[N], mfc='none')
            c = fss._local(dd, 'U', g, coeffs=True)
            if c is not None:
                used = np.abs(dd['h']/g - 1) <= w; ax.plot(dd['h'][used], dd['U'][used], 'o', ms=4, color=cols[N])
                hh = np.linspace(g*(1-w), g*(1+w), 50); ax.plot(hh, np.polyval(c, hh-g), '-', color=cols[N],
                                                                 label=f'N={N}: slope {c[-2]:.3g}')
        ax.axvline(g, color='k', lw=0.8, ls='--')
        ax.set_title(fr'pair ({p["N"]},{2*p["N"]}): $g_c$={g:.4g}, $1/\nu$={p["inv_nu"]:.3f}, $z$={p["z"]:.3f}', fontsize=9)
        ax.set_xlabel('h'); ax.legend(fontsize=7)
        if k == 0: ax.set_ylabel(fr'U near $g_c$ (filled: used, |h/g$_c$-1|$\leq${w})')
    fig.tight_layout(); plt.show()

def pair_scaling(alpha, data=None):
    data = data or fss.load(); ps = fss.pairs(data, alpha); tiv, tz = fss.target(alpha)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, key, lab, t, mk, col in [(0, 'inv_nu', r'$1/\nu$ (slope at crossing)', tiv, 'o', 'C0'),
                                    (0, 'inv_nu_max', r'$1/\nu$ (max. slope)', tiv, 's', 'C2'),
                                    (1, 'z', r'$z$ (gap at crossing)', tz, 'o', 'C0'),
                                    (1, 'z_max', r'$z$ (gap at max. slope)', tz, 's', 'C2')]:
        N = np.array([2*p['N'] for p in ps if np.isfinite(p.get(key, np.nan))])
        y = np.array([p[key] for p in ps if np.isfinite(p.get(key, np.nan))])
        ax[k].plot(1/N, y, mk, ms=7, color=col, label=lab)
        e = fss.extrapolate(ps, key)
        if e:
            NN = np.geomspace(e['N'].min(), 1e5, 200)
            ax[k].plot(1/NN, e['y_inf'] + e['c']*NN**(-e['omega']), '-', color=col,
                       label=fr'fit: $y_\infty$={e["y_inf"]:.3f}, $\omega$={e["omega"]:.2f}' + ('' if e['reliable'] else ' (unreliable)'))
            ax[k].plot(0, e['y_inf'], '*', color=col, mec='k', ms=12)
    for k, t in enumerate([tiv, tz]):
        if np.isfinite(t): ax[k].axhline(t, color='0.3', ls='--', lw=1, label='target (FRG / Q-FSS)')
        ax[k].set_xlabel('1/N  (N = larger size of the pair)'); ax[k].set_xlim(left=-0.002); ax[k].legend(fontsize=7)
    ax[0].set_ylabel(r'$1/\nu_{\rm eff}$'); ax[1].set_ylabel(r'$z_{\rm eff}$')
    ax[0].set_title(fr'$\alpha={alpha}$: pair exponents; fit $y_\infty+cN^{{-\omega}}$ needs $\geq$3 pairs', fontsize=10)
    fig.tight_layout(); plt.show()

def summary(res, save=None):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4)); c = FR.frg_curve('O1')
    for k, (i, lab) in enumerate([(2, r'$1/\nu$'), (1, r'$z$')]):
        for side in ['pos', 'neg']:
            ax[k].plot(c[side][0], c[side][i], '-', color='0.3', lw=1.6, label='FRG / MF' if side == 'pos' else None)
        ax[k].plot([1.75, 4.3], [1, 1], ':', color='0.3', lw=1.2, label='local Ising')
        aa = np.linspace(-4.3, -2, 20)
        ax[k].plot(aa, np.ones_like(aa) if k == 0 else -aa - 1, '-.', color='0.3', lw=1.2, label='dimer RG')
        q = 2/3 if k == 0 else 1/3
        ax[k].plot([-2/3, 2/3], [q, q], '--', color='0.5', lw=1.2, label='Q-FSS: pair values (MF)')
        ax[k].axvspan(-2/3, 2/3, color='0.93', zorder=0); ax[k].text(0, 1.55 if k == 0 else 3.2, 'MF', ha='center', fontsize=8, color='0.4')
        ax[k].set_xlabel(r'$\alpha$'); ax[k].set_ylabel(lab); ax[k].set_xlim(-4.3, 4.3)
        ax[k].set_ylim(0, 1.7 if k == 0 else 3.5)
    allN = sorted({p['N'] for ps in res.values() for p in ps}); cols = _cols(allN)
    for a, ps in res.items():
        a = float(a)
        for p in ps:
            for k, key in enumerate(['inv_nu', 'z']):
                if np.isfinite(p.get(key, np.nan)):
                    ax[k].plot(a, p[key], 'o', color=cols[p['N']], mec='k', mew=0.5, ms=7, zorder=5)
            for k, key in enumerate(['inv_nu_max', 'z_max']):
                if np.isfinite(p.get(key, np.nan)):
                    ax[k].plot(a, p[key], 's', mfc='none', mec=cols[p['N']], mew=1.4, ms=7, zorder=5)
        for k, key in [(0, 'inv_nu'), (0, 'inv_nu_max'), (1, 'z'), (1, 'z_max')]:
            e = fss.extrapolate(ps, key)
            if e and e['reliable']: ax[k].plot(a, e['y_inf'], '*', color='crimson', mec='k', mew=0.5, ms=12, zorder=6)
    for N in allN: ax[0].plot([], [], 'o', color=cols[N], mec='k', mew=0.5, label=f'pair ({N},{2*N})')
    ax[0].plot([], [], 's', mfc='none', mec='0.3', mew=1.4, label='max. slope of U')
    ax[0].plot([], [], '*', color='crimson', mec='k', ms=10, label=r'extrapolated ($\geq$3 pairs)')
    ax[0].legend(fontsize=7, loc='upper left', ncol=2)
    ax[0].set_title(r'(a) $1/\nu$: slope of $U$ at the crossing (o) / max. slope (open squares)', fontsize=10)
    ax[1].set_title(r'(b) $z$: gap at the crossing (o) / at max. slope (open squares)', fontsize=10)
    for a, ps in res.items():
        a = float(a); ps = [p for p in ps if np.isfinite(p.get('trunc', np.nan))]
        if not ps: continue
        p = ps[-1]; ds = fss.d_s(a); t = max(p['trunc'], 1e-16)
        ax[2].semilogy(ds, t, 'o' if a > 0 else 's', color='#0072B2' if a > 0 else '#D55E00', ms=8, mec='k', mew=0.5)
        ax[2].annotate(f'{a:g}', (ds, t), fontsize=7, xytext=(4, 3), textcoords='offset points')
    ax[2].plot([], [], 'o', color='#0072B2', label=r'$\alpha>0$'); ax[2].plot([], [], 's', color='#D55E00', label=r'$\alpha<0$ (Monna)')
    ax[2].set_xlabel(r'spectral dimension $d_s$'); ax[2].set_ylabel('max. truncation error, largest N (fixed χ)')
    ax[2].legend(fontsize=8); ax[2].set_title(r'(c) DMRG difficulty vs $d_s$', fontsize=10)
    fig.tight_layout()
    if save: fig.savefig(save + '.png', dpi=130); fig.savefig(save + '.pdf'); print('saved', save)
    else: plt.show()

def ultrametric(alphas, extreme, data=None):
    """Test of the dimer-decimation RG on the ultrametric side: h_c = sqrt(2) 4^alpha J, corrections O(r),
    r = 2^alpha; z = |alpha| - 1; 1/nu = 1. DMRG/ED pairs for the sweep alphas (alpha <= -1.5) and ED-only
    pairs for config.EXTREME."""
    data = data or fss.load(); fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    pts = []                                          # (alpha, N, g_c, 1/nu_m, z, z_m)
    for a in alphas:
        if a > -1.5 or a not in data: continue
        for p in fss.pairs(data, a):
            pts.append((a, p['N'], p['gc'], p.get('inv_nu_max', np.nan), p.get('z', np.nan), p.get('z_max', np.nan)))
    for a, ps in extreme.items():                     # pairs with N=4 are used for g_c only
        for p in ps: pts.append((a, p['N'], p['gc'], p['inv_nu_max'] if p['N'] >= 8 else np.nan, np.nan,
                                 p['z_max'] if p['N'] >= 8 else np.nan))
    pts = np.array(pts, float); Ns = sorted(set(pts[:, 1].astype(int))); cols = _cols(Ns)
    aa = np.linspace(-21, -1.3, 200); ax[0].semilogy(aa, fss.hc_rg(aa), '-', color='0.3', label=r'RG: $\sqrt{2}\,4^{\alpha}$')
    for N in Ns:
        m = pts[:, 1] == N; lab = f'pair ({N},{2*N})'
        ax[0].semilogy(pts[m, 0], pts[m, 2], 'o', color=cols[N], mec='k', mew=0.5, label=lab)
        ax[2].plot(-pts[m, 0], pts[m, 4], 'o', color=cols[N], mec='k', mew=0.5)
        ax[2].plot(-pts[m, 0], pts[m, 5], 's', mfc='none', mec=cols[N], mew=1.3)
        ax[3].plot(-pts[m, 0], pts[m, 3], 's', mfc='none', mec=cols[N], mew=1.3)
    acol = {a: plt.cm.plasma(0.85*i/max(1, len(set(pts[:, 0]))-1)) for i, a in enumerate(sorted(set(pts[:, 0])))}
    for a in sorted(set(pts[:, 0])):                  # finite-size convergence of h_c / RG prediction
        m = pts[:, 0] == a
        ax[1].plot(1/(2*pts[m, 1]), pts[m, 2]/fss.hc_rg(a), 'o-', color=acol[a], ms=5, label=fr'$\alpha={a:g}$')
    ax[1].axhline(1, color='0.3', lw=1); ax[1].set_xlim(left=0)
    x = np.linspace(1.5, 21, 50); ax[2].plot(x, x - 1, '-', color='0.3', label=r'RG: $|\alpha|-1$')
    ax[3].axhline(1, color='0.3', label=r'RG: $1/\nu=1$')
    ax[0].set_xlabel(r'$\alpha$'); ax[0].set_ylabel(r'$h_c/J$ (pair crossings)'); ax[0].legend(fontsize=7)
    ax[0].set_title('(a) critical field', fontsize=10)
    ax[1].set_xlabel('1/N  (N = larger size of the pair)'); ax[1].set_ylabel(r'$h_c(N/2,N)\,/\,\sqrt{2}\,4^{\alpha}$')
    ax[1].legend(fontsize=6, ncol=2); ax[1].set_title(r'(b) $h_c$/RG vs size: limit $1+O(r)$', fontsize=10)
    ax[2].set_xlabel(r'$|\alpha|$'); ax[2].set_ylabel(r'$z_{\rm eff}$ (o: at crossing, squares: at max. slope)')
    ax[2].legend(fontsize=8); ax[2].set_title('(c) dynamical exponent', fontsize=10)
    ax[3].set_xlabel(r'$|\alpha|$'); ax[3].set_ylabel(r'$1/\nu_{\rm eff}$ (max. slope)'); ax[3].set_ylim(0.5, 2)
    ax[3].legend(fontsize=8); ax[3].set_title(r'(d) $1/\nu$', fontsize=10)
    fig.tight_layout(); plt.show()

if __name__ == '__main__':
    summary(fss.summary(), save='pw2_quantum_fss')
