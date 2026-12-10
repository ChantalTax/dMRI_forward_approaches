"""Laplacian eigenbases for the unit disk and the unit ball (reflecting walls).

Everything here is dimensionless (radius 1) and computed once with NumPy/SciPy.
For a pore of radius R the physical quantities follow by scaling:

    eigenvalues  lambda_n = alpha_n**2 / R**2
    position     B_x = R * Bhat_x   (likewise y, z)

so the basis never has to be rebuilt when R changes, and R stays differentiable
in the PyTorch code.

The matrices returned are the matrix elements of the position operator in the
orthonormal Neumann eigenbasis u_n,

    Bhat_x[n, m] = integral over the pore of u_n(r) x u_m(r) dV,

and mode 0 is the constant mode. Real basis functions are used throughout
(cos/sin for the disk, real spherical harmonics for the ball), so every B is
real symmetric. Integrals are evaluated by Gauss quadrature, separately in the
radial and angular variables.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import optimize, special


@dataclass(frozen=True)
class Basis:
    """Dimensionless eigenbasis of a unit pore."""

    alpha: np.ndarray   # (N,) sqrt of dimensionless eigenvalues, alpha[0] = 0
    B: np.ndarray       # (d, N, N) position matrices, d = 2 (disk) or 3 (ball)
    labels: tuple       # per mode: (angular index..., radial index)

    @property
    def n_modes(self) -> int:
        return self.alpha.size


# ---------------------------------------------------------------- roots

def _roots(f, x_max: float, include_zero: bool, n_grid: int = 20000) -> np.ndarray:
    """All roots of f on (0, x_max] by sign change on a fine grid plus brentq."""
    x = np.linspace(1e-6, x_max, n_grid)
    y = f(x)
    idx = np.nonzero(np.sign(y[:-1]) * np.sign(y[1:]) < 0)[0]
    r = [optimize.brentq(f, x[i], x[i + 1], xtol=1e-14) for i in idx]
    if include_zero:
        r = [0.0] + r
    return np.asarray(r, dtype=float)


def disk_roots(n: int, x_max: float) -> np.ndarray:
    """Roots of J_n'(x) = 0 up to x_max (x = 0 included for n = 0)."""
    return _roots(lambda x: special.jvp(n, x), x_max, include_zero=(n == 0))


def ball_roots(l: int, x_max: float) -> np.ndarray:
    """Roots of j_l'(x) = 0 up to x_max (x = 0 included for l = 0)."""
    return _roots(lambda x: special.spherical_jn(l, x, derivative=True), x_max, include_zero=(l == 0))


# ---------------------------------------------------------------- radial helper

def _radial_matrix(funcs, power: int, n_quad: int) -> np.ndarray:
    """M[i, j] = integral_0^1 f_i(r) f_j(r) r**power dr, f_i normalised beforehand."""
    r, w = np.polynomial.legendre.leggauss(n_quad)
    r = 0.5 * (r + 1.0)
    w = 0.5 * w
    F = np.stack([f(r) for f in funcs])           # (n, Q)
    return (F * (w * r**power)) @ F.T


def _normalised(funcs, jac_power: int, n_quad: int):
    """Scale radial functions so that integral_0^1 f(r)**2 r**jac_power dr = 1."""
    norms = np.sqrt(np.diag(_radial_matrix(funcs, jac_power, n_quad)))
    return [(lambda r, f=f, c=c: f(r) / c) for f, c in zip(funcs, norms)]


# ---------------------------------------------------------------- disk

@lru_cache(maxsize=None)
def disk_basis(alpha_max: float = 20.0, n_quad: int = 400) -> Basis:
    """Unit disk, reflecting wall. Modes J_n(alpha r) {cos, sin}(n phi), alpha <= alpha_max."""
    # radial functions, one per (n, k)
    rad, rad_key = [], []
    n = 0
    while True:
        a = disk_roots(n, alpha_max)
        if a.size == 0:
            break
        for k, ak in enumerate(a):
            rad.append(lambda r, n=n, ak=ak: special.jv(n, ak * r))
            rad_key.append((n, k, ak))
        n += 1
    rad = _normalised(rad, 1, n_quad)
    Rr = _radial_matrix(rad, 2, n_quad)            # integral f_i f_j r * r dr

    # angular functions: 1/sqrt(2 pi), cos(n phi)/sqrt(pi), sin(n phi)/sqrt(pi)
    n_max = max(key[0] for key in rad_key)
    n_phi = 4 * n_max + 16
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    wphi = 2 * np.pi / n_phi
    ang, ang_key = [], []
    for nn in range(n_max + 1):
        if nn == 0:
            ang.append(np.full(n_phi, 1 / np.sqrt(2 * np.pi)))
            ang_key.append((0, 0))
        else:
            ang.append(np.cos(nn * phi) / np.sqrt(np.pi))
            ang_key.append((nn, 0))
            ang.append(np.sin(nn * phi) / np.sqrt(np.pi))
            ang_key.append((nn, 1))
    A = np.stack(ang)
    Ax = (A * (wphi * np.cos(phi))) @ A.T
    Ay = (A * (wphi * np.sin(phi))) @ A.T

    # tensor modes (angular a, radial i) with matching n, sorted by alpha
    modes = []
    for ia, (na, s) in enumerate(ang_key):
        for ir, (nr, k, ak) in enumerate(rad_key):
            if nr == na:
                modes.append((ak, ia, ir, (na, s, k)))
    modes.sort(key=lambda m: (m[0], m[3]))
    alpha = np.array([m[0] for m in modes])
    ia = np.array([m[1] for m in modes])
    ir = np.array([m[2] for m in modes])
    radial = Rr[np.ix_(ir, ir)]
    B = np.stack([radial * Ax[np.ix_(ia, ia)], radial * Ay[np.ix_(ia, ia)]])
    B[np.abs(B) < 1e-13] = 0.0
    return Basis(alpha=alpha, B=B, labels=tuple(m[3] for m in modes))


# ---------------------------------------------------------------- ball

def _real_sph_harm(l: int, m: int, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Real orthonormal spherical harmonic; theta polar, phi azimuth."""
    Y = special.sph_harm_y(l, abs(m), theta, phi)
    if m == 0:
        return Y.real
    return np.sqrt(2) * (Y.real if m > 0 else Y.imag)


@lru_cache(maxsize=None)
def ball_basis(alpha_max: float = 15.0, n_quad: int = 400) -> Basis:
    """Unit ball, reflecting wall. Modes j_l(alpha r) Y_lm(theta, phi), alpha <= alpha_max."""
    rad, rad_key = [], []
    l = 0
    while True:
        a = ball_roots(l, alpha_max)
        if a.size == 0:
            break
        for k, ak in enumerate(a):
            rad.append(lambda r, l=l, ak=ak: special.spherical_jn(l, ak * r))
            rad_key.append((l, k, ak))
        l += 1
    rad = _normalised(rad, 2, n_quad)
    Rr = _radial_matrix(rad, 3, n_quad)            # integral f_i f_j r * r^2 dr

    l_max = max(key[0] for key in rad_key)
    # product quadrature, exact for the polynomial degrees involved
    n_th = l_max + 8
    ct, wct = np.polynomial.legendre.leggauss(n_th)
    n_phi = 2 * l_max + 8
    ph = 2 * np.pi * np.arange(n_phi) / n_phi
    TH, PH = np.meshgrid(np.arccos(ct), ph, indexing="ij")
    W = np.broadcast_to(wct[:, None] * (2 * np.pi / n_phi), TH.shape).ravel()
    xyz = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)]).reshape(3, -1)
    ang, ang_key = [], []
    for ll in range(l_max + 1):
        for m in range(-ll, ll + 1):
            ang.append(_real_sph_harm(ll, m, TH, PH).ravel())
            ang_key.append((ll, m))
    A = np.stack(ang)
    Aw = A * W
    Axyz = [(Aw * xyz[c]) @ A.T for c in range(3)]

    modes = []
    for ia, (la, m) in enumerate(ang_key):
        for ir, (lr, k, ak) in enumerate(rad_key):
            if lr == la:
                modes.append((ak, ia, ir, (la, m, k)))
    modes.sort(key=lambda md: (md[0], md[3]))
    alpha = np.array([md[0] for md in modes])
    ia = np.array([md[1] for md in modes])
    ir = np.array([md[2] for md in modes])
    radial = Rr[np.ix_(ir, ir)]
    B = np.stack([radial * Ac[np.ix_(ia, ia)] for Ac in Axyz])
    B[np.abs(B) < 1e-13] = 0.0
    return Basis(alpha=alpha, B=B, labels=tuple(md[3] for md in modes))
