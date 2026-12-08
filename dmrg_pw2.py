"""DMRG for the PW2 TFIM with Z2 parity conservation (TeNPy).
We use the rotated basis  H = -sum_{i<j} J_ij Sx_i Sx_j - h sum_i Sz_i  (unitarily equivalent), in which
P = prod_i (2 Sz_i) is a TeNPy 'parity' charge. Then
  E0 = ground state of the even sector,  E1 = ground state of the odd sector,
so the gap is two ground-state calculations, with no orthogonality constraint.
Order parameter M = sum_i Sx_i; Binder U from <M^2>, <M^4> via the MPO of M^2 (bond dimension 3).
For alpha<0 the sites are placed along the MPS in Monna (bit-reversed) order."""
import warnings; warnings.filterwarnings("ignore")
import logging; logging.getLogger('tenpy').setLevel(logging.ERROR)
import numpy as np
from tenpy.networks.site import SpinHalfSite
from tenpy.models.model import CouplingModel, MPOModel
from tenpy.models.lattice import Chain
from tenpy.networks.mps import MPS
from tenpy.networks.mpo import MPO
from tenpy.algorithms import dmrg
import ed

def bitrev_perm(N):
    L = int(round(np.log2(N)))
    return np.array([int(f'{i:0{L}b}'[::-1], 2) for i in range(N)])

def auto_perm(N, alpha):
    return bitrev_perm(N) if alpha < 0 else None

def _lattice(N):
    return Chain(N, SpinHalfSite(conserve='parity'), bc='open', bc_MPS='finite')

def minimal_mpo(lat, J, h, tol=1e-12):
    """Exact MPO of  H = sum_{i<j} J_ij X_i X_j + sum_i h_i Z_i  (X='Sx', Z='Sz' entries supplied as
    coefficients) with the minimal number of channels, 2 + rank J[:l, l:] at every cut l.
    Channels at cut l: [IdL, pending_1..r_l, IdR]. Pending channel k carries sum_{i<l} A_l[i,k] X_i and is
    completed by sum_{j>=l} C_l[k,j] X_j, where C_l is an orthonormal basis of the row space of J[:l, l:]."""
    N = J.shape[0]; Ju = np.triu(J, 1)
    C = [np.zeros((0, N - l)) for l in range(N + 1)]
    for l in range(1, N):
        B = Ju[:l, l:]
        if np.abs(B).max() > 0:
            _, sv, Vh = np.linalg.svd(B, full_matrices=False)
            C[l] = Vh[sv > tol*sv[0]]
    grids = []
    for l in range(N):                      # site l maps cut l -> cut l+1
        rL, rR = len(C[l]), len(C[l+1]); DL, DR = rL + 2, rR + 2
        g = [[None]*DR for _ in range(DL)]
        g[0][0] = [('Id', 1.0)]; g[DL-1][DR-1] = [('Id', 1.0)]
        g[0][DR-1] = [('Sz', float(h[l]))]
        if rR:
            new = Ju[l, l+1:] @ C[l+1].T                         # place X_l in pending channels
            for k2 in range(rR):
                if abs(new[k2]) > tol: g[0][1+k2] = [('Sx', float(new[k2]))]
        if rL:
            done = C[l][:, 0]                                    # complete with X_l
            T = C[l][:, 1:] @ C[l+1].T if rR else np.zeros((rL, 0))
            for k in range(rL):
                if abs(done[k]) > tol: g[1+k][DR-1] = [('Sx', float(done[k]))]
                for k2 in range(rR):
                    if abs(T[k, k2]) > tol: g[1+k][1+k2] = [('Id', float(T[k, k2]))]
        grids.append(g)
    IdL = [0]*(N+1); IdR = [len(C[l]) + 1 for l in range(N + 1)]
    return MPO.from_grids(lat.mps_sites(), grids, bc='finite', IdL=IdL, IdR=IdR)

class PW2TFIM(MPOModel):
    def __init__(self, N, alpha, h, perm=None):
        lat = _lattice(N); J = ed.couplings(N, alpha)
        if perm is not None: J = J[np.ix_(perm, perm)]
        # rotated basis: H = -sum J_ij Sx_i Sx_j - h sum Sz_i
        MPOModel.__init__(self, lat, minimal_mpo(lat, -J, -h*np.ones(N)))

_M2 = {}
def M2_mpo(N):
    """MPO of M^2 = N/4 + 2 sum_{i<j} Sx_i Sx_j (permutation invariant, so ordering-independent)."""
    if N not in _M2:
        lat = _lattice(N); cm = CouplingModel(lat)
        cm.add_exponentially_decaying_coupling(2.0, 1.0, 'Sx', 'Sx')
        cm.add_onsite(0.25*np.ones(N), 0, 'Id'); _M2[N] = cm.calc_H_MPO()
    return _M2[N]

def ground(model, N, chi, sector='even', psi0=None, nsweeps=20,
           max_E_err=1e-7, max_S_err=1e-4, min_sweeps=4):
    """Lowest state in the given parity sector. Early stopping; optional warm start psi0."""
    if psi0 is None:
        st = ['up']*N
        if sector == 'odd': st[0] = 'down'
        psi = MPS.from_product_state(model.lat.mps_sites(), st, bc='finite')
    else:
        psi = psi0.copy()
    opts = dict(trunc_params=dict(chi_max=chi, svd_min=1e-10), max_sweeps=nsweeps,
                min_sweeps=min_sweeps, mixer=True, combine=True, max_E_err=max_E_err,
                max_S_err=max_S_err, max_trunc_err=1.0, norm_tol=1e-3)
    eng = dmrg.TwoSiteDMRGEngine(psi, model, opts)
    E, psi = eng.run()
    return E, psi, float(max(eng.sweep_stats['max_trunc_err'][-1:] or [0.0]))

def binder(psi, N, chi):
    phi = psi.copy()
    M2_mpo(N).apply(phi, dict(compression_method='SVD',
                              trunc_params=dict(chi_max=3*chi, svd_min=1e-12)))
    M2 = float(np.real(psi.overlap(phi))); M4 = float(np.real(phi.overlap(phi)))
    return 1 - M4/(3*M2**2), 4*M2/N**2

def point(N, alpha, h, chi, gap=True, warm=None):
    """All observables at one (N, alpha, h). warm = dict(even=psi, odd=psi) from the previous h."""
    warm = warm or {}; perm = auto_perm(N, alpha); m = PW2TFIM(N, alpha, h, perm=perm)
    E0, psi, tr = ground(m, N, chi, 'even', warm.get('even'))
    U, m2 = binder(psi, N, chi)
    rec = dict(N=N, alpha=alpha, h=h, chi=chi, E0=float(E0), U=U, m2=m2,
               Smax=float(max(psi.entanglement_entropy())), trunc=tr, src='DMRG')
    new = dict(even=psi)
    if gap:
        E1, psi1, tr1 = ground(m, N, chi, 'odd', warm.get('odd'))
        rec.update(gap=float(E1 - E0), trunc=max(tr, tr1)); new['odd'] = psi1
    return rec, new
