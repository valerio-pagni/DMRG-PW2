"""
pw2.py — Power-of-Two (PW2) coupling matrix, spectrum, and normalisations.

Definitions follow main_pw2.tex / supmat_pw2.tex:

Real-space coupling, Eq. (PW2 couplings):
    J_ij^PW2 = N_alpha * J * sum_{n=0}^{L-1} delta_{|i-j|, 2^n} * 2^{-alpha n}
with |i-j| the RING distance on N = 2^L sites.

Momentum space, Eq. (PW2 spectrum) / supmat Eq. (PW2_spectrum):
    J~_q = N_alpha * sum_{n=0}^{L-1} w_n * 2^{-alpha n} * cos(2^n q),
    q = 2*pi*m/N,   m = 0,...,N-1,
    w_n = 2 for 2^n < N/2  (n = 0,...,L-2),
    w_n = 1 for 2^n = N/2  (n = L-1).      [footnote under Eq. (PW2 spectrum)]

Normalisation conventions:
    - 'paper' :  N_alpha = 1        for alpha >= 0
                 N_alpha = N^alpha  for alpha <  0   (Kac, energy extensivity)
    - 'MC'    :  N_alpha = c / S_alpha(N)   for ALL alpha
                 => J~_0 == c * J  held EXACTLY constant in N and alpha
                 (unified Kac-type normalisation; T_c window alpha-independent)

      S_alpha(N) = sum_{n=0}^{L-1} w_n 2^{-alpha n}  is the raw (un-normalised)
      per-site coupling sum; J~_0 = N_alpha * J * S_alpha(N).

All couplings are circulant (translation invariant on the ring), so the full
N x N matrix is fixed by its first row, and the eigenvalues are exactly {J~_q}.
"""

from __future__ import annotations
import numpy as np


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _L(N: int) -> int:
    L = int(round(np.log2(N)))
    if 2 ** L != N:
        raise ValueError(f"N must be a power of two, got N={N}")
    return L


def _weights(N: int) -> np.ndarray:
    """w_n: 2 for n=0..L-2 (distinct +-r neighbours), 1 for n=L-1 (r=N/2)."""
    L = _L(N)
    w = np.full(L, 2.0)
    w[-1] = 1.0            # the r = N/2 neighbour is self-paired
    return w


def S_alpha(N: int, alpha: float) -> float:
    """Raw per-site coupling sum S_alpha(N) = sum_n w_n 2^{-alpha n}.

    Closed form (alpha != 0):
        S = (N/2)^{-alpha} + 2 [ (N/2)^{-alpha} - 1 ] / (2^{-alpha} - 1)
    and S_0(N) = 2*log2(N) - 1.
    This function uses the direct sum (robust for all alpha, incl. 0).
    """
    L = _L(N)
    n = np.arange(L)
    w = _weights(N)
    return float(np.sum(w * 2.0 ** (-alpha * n)))


def normalization(N: int, alpha: float, convention: str = "paper",
                  c: float = 1.0) -> float:
    """N_alpha for the requested convention."""
    if convention == "paper":
        return 1.0 if alpha >= 0 else float(N) ** alpha
    if convention == "MC":
        return c / S_alpha(N, alpha)
    raise ValueError("convention must be 'paper' or 'MC'")


# ---------------------------------------------------------------------------
# real-space coupling matrix
# ---------------------------------------------------------------------------
def pw2_first_row(N: int, alpha: float, J: float = 1.0,
                  convention: str = "paper", c: float = 1.0) -> np.ndarray:
    """First row r[o] of the circulant PW2 coupling matrix, o = 0..N-1.

    r[o] = N_alpha * J * 2^{-alpha n}   if ring-distance min(o, N-o) = 2^n,
         = 0                            otherwise;   r[0] = 0 (no self-coupling).
    """
    L = _L(N)
    row = np.zeros(N)
    for o in range(1, N):
        d = min(o, N - o)
        if d & (d - 1) == 0:          # d is a power of two (d >= 1)
            n = d.bit_length() - 1    # d = 2^n
            if n <= L - 1:
                row[o] = 2.0 ** (-alpha * n)
    row *= J * normalization(N, alpha, convention, c)
    return row


def pw2_matrix(N: int, alpha: float, J: float = 1.0,
               convention: str = "paper", c: float = 1.0) -> np.ndarray:
    """Full symmetric N x N PW2 coupling matrix (circulant)."""
    row = pw2_first_row(N, alpha, J, convention, c)
    # circulant: M[i,j] = row[(j-i) mod N]
    idx = (np.arange(N)[None, :] - np.arange(N)[:, None]) % N
    return row[idx]


# ---------------------------------------------------------------------------
# momentum space
# ---------------------------------------------------------------------------
def pw2_spectrum_fft(N: int, alpha: float, J: float = 1.0,
                     convention: str = "paper", c: float = 1.0) -> np.ndarray:
    """Eigenvalues J~_q (indexed by m = 0..N-1) via FFT of the first row.

    For a symmetric circulant matrix the eigenvalues equal the real DFT of the
    first row and are the exact eigenvalues of pw2_matrix.
    """
    row = pw2_first_row(N, alpha, J, convention, c)
    vals = np.fft.fft(row)
    return vals.real.copy()


def pw2_spectrum_formula(N: int, alpha: float, J: float = 1.0,
                         convention: str = "paper", c: float = 1.0) -> np.ndarray:
    """J~_q from the explicit momentum-space sum, Eq. (PW2 spectrum).

    J~_q = N_alpha * J * sum_n w_n 2^{-alpha n} cos(2^n q),  q = 2 pi m / N.
    """
    L = _L(N)
    n = np.arange(L)
    w = _weights(N)
    coeff = w * 2.0 ** (-alpha * n)                      # w_n 2^{-alpha n}
    r = 2.0 ** n                                         # r_n = 2^n
    m = np.arange(N)
    q = 2.0 * np.pi * m / N
    # J~_q[m] = sum_n coeff[n] cos(r_n q_m)
    Jq = (coeff[None, :] * np.cos(np.outer(q, r))).sum(axis=1)
    Jq *= J * normalization(N, alpha, convention, c)
    return Jq


# ---------------------------------------------------------------------------
# zero mode: closed forms
# ---------------------------------------------------------------------------
def Jtilde0_closed_finiteN(N: int, alpha: float, J: float = 1.0,
                           convention: str = "paper", c: float = 1.0) -> float:
    """Closed-form finite-N zero mode J~_0 = J_eff (MF section of supmat).

        alpha > 0:  (N/2)^{-a} + 2[(N/2)^{-a} - 1]/(2^{-a} - 1)
        alpha = 0:  2*log2(N) - 1
        alpha < 0:  2^a + 2[2^a - N^a]/(2^{-a} - 1)
    (the two alpha!=0 branches are the SAME raw sum S_alpha; the alpha<0 one is
     written after folding in the paper Kac factor N^alpha.)  Then x N_alpha * J.
    """
    L = _L(N)
    if alpha == 0.0:
        raw = 2.0 * L - 1.0
    else:
        # raw sum S_alpha in closed form (valid for either sign of alpha)
        half = (N / 2.0) ** (-alpha)
        raw = half + 2.0 * (half - 1.0) / (2.0 ** (-alpha) - 1.0)
    return J * normalization(N, alpha, convention, c) * raw


def Jtilde0_closed_thermo(alpha: float, J: float = 1.0) -> float:
    """Thermodynamic-limit J~_0 in the PAPER convention (supmat LSWT / MF).

        alpha > 0:  2 (1 - 2^{-alpha})^{-1}
        alpha < 0:  (2^alpha + 1)(2^{-alpha} - 1)^{-1}
        alpha = 0:  diverges (returns +inf)
    """
    if alpha > 0:
        return J * 2.0 / (1.0 - 2.0 ** (-alpha))
    if alpha < 0:
        return J * (2.0 ** alpha + 1.0) / (2.0 ** (-alpha) - 1.0)
    return np.inf


# ---------------------------------------------------------------------------
# spectral gap -> spectral dimension   (J~_max - J~_next ~ N^{-2/d_s})
# ---------------------------------------------------------------------------
def spectral_gap(N: int, alpha: float, convention: str = "paper",
                 c: float = 1.0) -> float:
    """Gap between the two largest eigenvalues of the (normalised) spectrum."""
    Jq = np.sort(pw2_spectrum_fft(N, alpha, 1.0, convention, c))
    return float(Jq[-1] - Jq[-2])


def spectral_dimension_fit(alpha: float, Ns, convention: str = "paper",
                           c: float = 1.0):
    """Fit log(gap) vs log(N): gap ~ N^{-2/d_s}; return (d_s, slope, gaps)."""
    Ns = np.asarray(Ns, dtype=float)
    gaps = np.array([spectral_gap(int(N), alpha, convention, c) for N in Ns])
    slope = np.polyfit(np.log(Ns), np.log(gaps), 1)[0]
    d_s = -2.0 / slope
    return d_s, slope, gaps
