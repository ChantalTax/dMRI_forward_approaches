"""Closed-form reference signals used to check the matrix method (NumPy/SciPy).

* Gaussian phase approximation (GPD) for PGSE:
  Murday & Cotts (1968) for spheres, Van Gelderen et al. (1994) for cylinders
  (perpendicular to the axis). Exact to order G^2, so they must agree with the
  matrix method at small gradients for any delta, Delta.
* Narrow-pulse, long-diffusion-time limit: |form factor|^2 (Callaghan 1991).
"""

from __future__ import annotations

import numpy as np
from scipy import special

from .basis import ball_roots, disk_roots
from .signal import GAMMA


def _gpd_pgse(G, delta, Delta, R, D, roots, denom_shift, gamma):
    a = roots[roots > 0] / R                       # alpha_m in 1/m
    a2D = a**2 * D
    brack = (
        2 * delta / a2D
        - (2 + np.exp(-a2D * (Delta - delta)) - 2 * np.exp(-a2D * delta)
           - 2 * np.exp(-a2D * Delta) + np.exp(-a2D * (Delta + delta))) / a2D**2
    )
    s = np.sum(brack / (a**2 * (a**2 * R**2 - denom_shift)))
    return np.exp(-2 * gamma**2 * G**2 * s)


def gpd_pgse_sphere(G, delta, Delta, R, D, n_roots_alpha=200.0, gamma=GAMMA):
    """Murday-Cotts PGSE signal for a sphere of radius R (GPD)."""
    return _gpd_pgse(G, delta, Delta, R, D, ball_roots(1, n_roots_alpha), 2.0, gamma)


def gpd_pgse_cylinder(G, delta, Delta, R, D, n_roots_alpha=200.0, gamma=GAMMA):
    """Van Gelderen PGSE signal across a cylinder of radius R (GPD)."""
    return _gpd_pgse(G, delta, Delta, R, D, disk_roots(1, n_roots_alpha), 1.0, gamma)


def narrow_pulse_sphere(q, R):
    """|F(q)|^2 for a sphere, q = gamma G delta in 1/m."""
    x = np.asarray(q, dtype=float) * R
    x = np.where(x == 0, 1e-12, x)
    return (3 * special.spherical_jn(1, x) / x) ** 2


def narrow_pulse_cylinder(q, R):
    """|F(q)|^2 across a cylinder, q = gamma G delta in 1/m."""
    x = np.asarray(q, dtype=float) * R
    x = np.where(x == 0, 1e-12, x)
    return (2 * special.j1(x) / x) ** 2


def misst_scheme(pore, G, dt, radius, D, gstep=0.04 / 100, axis=(0.0, 0.0, 1.0), gamma=GAMMA):
    """MISST v0.95's own discretisation, re-implemented with NumPy for comparison.

    The amplitude of each interval is quantised to n = round(|G| / gstep) and the
    kick is A(gstep)^n with the first-order A(q) = I + i q (g_hat . B),
    q = gamma dt gstep; the signal is S^T R A^n1 R A^n2 ... R S with S = e_0.
    (MISST's S also carries a first-order kick, which changes E by O(q^2).)
    ``pore`` is a :class:`Sphere` or :class:`Cylinder`; G has shape (K, 3).
    For a cylinder the parallel part is the exact Gaussian factor.
    """
    from .signal import Cylinder, cylinder_frame
    import torch

    G = np.asarray(G, dtype=float)
    B = pore.B.cpu().numpy() * radius
    lam = pore.alpha2.cpu().numpy() / radius**2
    Rm = np.exp(-D * lam * dt)
    E_par = 1.0
    if isinstance(pore, Cylinder):
        e1, e2, n = (t.numpy() for t in cylinder_frame(torch.as_tensor(axis, dtype=torch.float64)))
        g_par = G @ n
        F = np.cumsum(g_par) * dt
        E_par = np.exp(-gamma**2 * D * np.sum(F**2) * dt)   # MISST's Riemann sum
        G = np.stack([G @ e1, G @ e2], axis=1)
    q = gamma * dt * gstep
    N = lam.size
    v = np.zeros(N, dtype=complex)
    v[0] = 1.0
    for gk in G:
        mag = np.linalg.norm(gk)
        nk = int(round(mag / gstep))
        if nk:
            A = np.eye(N) - 1j * q * np.tensordot(gk / mag, B, axes=1)
            v = np.linalg.matrix_power(A, nk) @ v
        v = Rm * v
    return E_par * v[0]
