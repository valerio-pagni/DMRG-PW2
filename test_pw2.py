"""Regression checks for pw2.py. Run: python3 test_pw2.py"""
import numpy as np
import pw2

TOL = 1e-10
Ns = [4, 8, 16, 32, 64]
alphas = [-3.0, -2.0, -1.3, -0.5, 0.0, 0.5, 1.3, 2.0, 3.0]
convs = ["paper", "MC"]


def test_structure():
    for N in Ns:
        L = int(round(np.log2(N)))
        row = pw2.pw2_first_row(N, 0.7)
        offs = sorted(o for o in range(N) if abs(row[o]) > 0)
        exp = sorted(set(o for n in range(L) for o in [2 ** n % N, (N - 2 ** n) % N]) - {0})
        assert offs == exp, (N, offs, exp)
    print("ok  structure (2^n neighbours, N/2 single)")


def test_fft_vs_formula():
    e = 0
    for c in convs:
        for N in Ns:
            for a in alphas:
                e = max(e, np.max(np.abs(pw2.pw2_spectrum_fft(N, a, convention=c)
                                         - pw2.pw2_spectrum_formula(N, a, convention=c))))
    assert e < TOL, e
    print(f"ok  FFT == momentum formula   (max err {e:.1e})")


def test_zero_mode_routes():
    e = 0
    for c in convs:
        for N in Ns:
            for a in alphas:
                row = pw2.pw2_first_row(N, a, convention=c).sum()
                eig = pw2.pw2_spectrum_fft(N, a, convention=c)[0]
                cl = pw2.Jtilde0_closed_finiteN(N, a, convention=c)
                e = max(e, abs(row - eig), abs(row - cl))
    assert e < TOL, e
    print(f"ok  J~_0: rowsum == eig(0) == closed form   (max err {e:.1e})")


def test_thermo_limit():
    Nbig = 2 ** 20
    for a in [-2.0, -0.7, 0.5, 1.5, 3.0]:
        fin = pw2.Jtilde0_closed_finiteN(Nbig, a, convention="paper")
        th = pw2.Jtilde0_closed_thermo(a)
        tol = 10.0 * Nbig ** (-abs(a))          # tail scales as N^{-|alpha|}
        assert abs(fin - th) / abs(th) < tol, (a, fin, th, tol)
    print("ok  finite-N -> thermodynamic-limit closed form (tail ~ N^-|a|)")


def test_mc_pins_J0():
    e = 0
    for N in Ns + [512, 4096]:
        for a in alphas:
            e = max(e, abs(pw2.Jtilde0_closed_finiteN(N, a, convention="MC", c=1.0) - 1.0))
    assert e < TOL, e
    print(f"ok  MC convention pins J~_0 = c exactly   (max err {e:.1e})")


def test_pure_rescale():
    spread = 0
    for N in [8, 16, 32, 64]:
        for a in alphas:
            Mp = pw2.pw2_matrix(N, a, convention="paper")
            Mc = pw2.pw2_matrix(N, a, convention="MC")
            m = np.abs(Mp) > 0
            r = Mc[m] / Mp[m]
            spread = max(spread, r.max() - r.min())
    assert spread < TOL, spread
    print(f"ok  paper->MC is a single global scalar   (max bond spread {spread:.1e})")


def test_matrix_symmetric():
    for N in Ns:
        for a in alphas:
            for c in convs:
                M = pw2.pw2_matrix(N, a, convention=c)
                assert np.allclose(M, M.T) and np.allclose(np.diag(M), 0)
    print("ok  matrix symmetric, zero diagonal")


if __name__ == "__main__":
    for t in [test_structure, test_fft_vs_formula, test_zero_mode_routes,
              test_thermo_limit, test_mc_pins_J0, test_pure_rescale,
              test_matrix_symmetric]:
        t()
    print("\nALL PASSED")
