"""FRG quantum critical exponents for the PW2 paper (from project docs
quantum_exponents_FRG). O(1) Ising = TFIM; O(2) XY = XXZ.
Ultrametric interacting side (alpha<0, |alpha|<1.75) mirrors alpha>0 under alpha->|alpha|;
the explicitly-computed alpha in [-2,-1.775] carries the z>1 window.
Mean-field region |alpha|<2/3: z=|alpha|/2, 1/nu=|alpha| (analytic, exact)."""
import numpy as np

# --- O(1) Ising (TFIM) ---
alpha_pos_O1=np.array([0.7,0.75,0.8,0.85,0.9,0.95,1.0,1.05,1.1,1.15,1.2,1.25,1.3,1.35,1.4,1.45,1.5,1.55,1.6,1.65,1.7,1.75])
z_pos_O1=np.array([0.350,0.376,0.402,0.429,0.456,0.484,0.513,0.542,0.571,0.602,0.632,0.662,0.694,0.725,0.756,0.788,0.819,0.851,0.883,0.915,0.947,0.979])
nuInv_pos_O1=np.array([0.6862929,0.7026197,0.7224244,0.7405744,0.7584651,0.7751440,0.7913201,0.8053802,0.8220839,0.8337404,0.8483895,0.8579148,0.8676494,0.8777999,0.8887126,0.8945562,0.9001809,0.9059721,0.9115712,0.9176716,0.9177906,0.9166946])
alpha_neg_O1=np.array([-1.775,-1.8,-1.825,-1.85,-1.875,-1.9,-1.925,-1.95,-1.975,-2.0])
z_neg_O1=np.array([0.995,1.010,1.026,1.042,1.058,1.073,1.089,1.105,1.120,1.136])
nuInv_neg_O1=np.array([0.9155391,0.9143836,0.9114263,0.9084691,0.9070981,0.9057272,0.9052464,0.9061435,0.9065338,0.9015823])

# --- O(2) XY (XXZ) ---
alpha_pos_O2=np.array([0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.7,1.75,1.8,1.85,1.9,1.95,1.975])
z_pos_O2=np.array([0.3500925,0.4018194,0.4559522,0.5122424,0.5700522,0.6287816,0.6877112,0.7462064,0.8033301,0.8580718,0.9084817,0.9311708,0.9517592,0.9698016,0.9847207,0.9954937,0.9987886])
nuInv_pos_O2=np.array([0.6863226,0.7038073,0.7160450,0.7162334,0.7035166,0.6763678,0.6326564,0.5702643,0.4876517,0.3871412,0.2784895,0.2265587,0.1787339,0.1343812,0.0913247,0.0473854,0.0258802])

from scipy.interpolate import PchipInterpolator

def _nodes(sym):
    """Smoothed nodes in |alpha| for the interacting region: the MF value at |alpha|=2/3 (where FRG joins the
    Gaussian fixed point), then every 3rd FRG point; for O1 alpha<0 the explicit points -1.775...-2 (every 3rd).
    No fitting: the curve passes through the selected raw points."""
    ap, zp, ip = (alpha_pos_O1, z_pos_O1, nuInv_pos_O1) if sym == 'O1' else (alpha_pos_O2, z_pos_O2, nuInv_pos_O2)
    k = np.r_[np.arange(2, len(ap) - 1, 3), len(ap) - 1]          # skip 0.7 (joins MF), keep the last point
    A = np.r_[2/3, ap[k]]; Z = np.r_[1/3, zp[k]]; I = np.r_[2/3, ip[k]]
    pos = (A, Z, I); neg = pos
    if sym == 'O1':                       # explicit ultrametric data: the raw points, every 3rd (incl. -2)
        an = np.abs(alpha_neg_O1); kn = np.r_[np.arange(0, len(an) - 1, 3), len(an) - 1]
        neg = (np.r_[A, an[kn]], np.r_[Z, z_neg_O1[kn]], np.r_[I, nuInv_neg_O1[kn]])
    return pos, neg

def frg_curve(sym='O1'):
    """Smooth z(alpha), 1/nu(alpha): exact MF (z=|a|/2, 1/nu=|a|) for |a|<2/3, then a shape-preserving
    (PCHIP) interpolation through the smoothed FRG nodes. alpha<0 mirrors alpha>0 up to |a|=1.75 and then
    follows the explicit ultrametric FRG data (z>1 window) down to -2."""
    out = {}
    for side, (A, Z, I), sgn in zip(['pos', 'neg'], _nodes(sym), [1, -1]):
        a = np.linspace(0.005, A.max(), 400)
        z = np.where(a < 2/3, a/2, PchipInterpolator(A, Z)(np.clip(a, 2/3, None)))
        iv = np.where(a < 2/3, a, PchipInterpolator(A, I)(np.clip(a, 2/3, None)))
        out[side] = (sgn*a, z, iv) if sgn > 0 else (sgn*a[::-1], z[::-1], iv[::-1])
    return out

def frg_at(alpha,sym='O1'):
    """FRG (z,1/nu) at a single alpha (for annotating data points)."""
    c=frg_curve(sym); A,Z,I=c['pos'] if alpha>0 else c['neg']
    return float(np.interp(alpha,A,Z)), float(np.interp(alpha,A,I))

if __name__=='__main__':
    for a in [0.5,1.3,-1.3]:
        z,iv=frg_at(a,'O1'); print(f'alpha={a:+.1f}: FRG z={z:.3f} 1/nu={iv:.3f} nu={1/iv:.3f}')
