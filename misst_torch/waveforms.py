"""Sampled gradient waveforms, shape (K, 3), piecewise constant over steps of length dt.

All waveforms are *effective* gradients: the sign flip of the 180 degree
refocusing pulse is already applied, so a diffusion-weighted echo needs
integral G dt = 0. Units: T/m and s.

``from_misst`` / ``to_misst`` convert to and from MISST's M x 3K layout
[G1x(1) G1y(1) G1z(1) G1x(2) ...].
"""

from __future__ import annotations

import numpy as np


def _unit(direction):
    d = np.asarray(direction, dtype=float)
    return d / np.linalg.norm(d)


def _steps(t_end, dt):
    return int(round(t_end / dt))


def pgse(G, delta, Delta, dt, direction=(1, 0, 0)):
    """Pulsed gradient spin echo: +G for delta, wait, -G for delta (start of 2nd lobe at Delta)."""
    nd, nD = _steps(delta, dt), _steps(Delta, dt)
    g = np.zeros(nD + nd)
    g[:nd] = G
    g[nD:nD + nd] = -G
    return g[:, None] * _unit(direction)


def ogse(G, delta, Delta, dt, n_periods, direction=(1, 0, 0), kind="cos"):
    """Oscillating gradients: two lobes of n_periods each, mirrored about the 180 pulse.

    kind = "cos" (cos-OGSE, cos ramp of the first half period kept as is),
    "sin" or "square" (square wave, phase of a sine).
    """
    nd, nD = _steps(delta, dt), _steps(Delta, dt)
    t = (np.arange(nd) + 0.5) * dt
    w = 2 * np.pi * n_periods / delta
    if kind == "cos":
        lobe = np.cos(w * t)
    elif kind == "sin":
        lobe = np.sin(w * t)
    elif kind == "square":
        lobe = np.sign(np.sin(w * t))
    else:
        raise ValueError(kind)
    g = np.zeros(nD + nd)
    g[:nd] = G * lobe
    g[nD:nD + nd] = -G * lobe
    return g[:, None] * _unit(direction)


def dde(G, delta, Delta, mixing, dt, dir1=(1, 0, 0), dir2=(0, 1, 0)):
    """Double diffusion encoding: two PGSE blocks, the second starting `mixing` after the first ends."""
    w1 = pgse(G, delta, Delta, dt, dir1)
    w2 = pgse(G, delta, Delta, dt, dir2)
    gap = np.zeros((_steps(mixing, dt), 3))
    return np.concatenate([w1, gap, w2])


def from_misst(G_misst):
    """MISST layout (M, 3K) -> (M, K, 3)."""
    G_misst = np.asarray(G_misst)
    return G_misst.reshape(G_misst.shape[0], -1, 3)


def to_misst(G):
    """(M, K, 3) -> MISST layout (M, 3K)."""
    G = np.asarray(G)
    return G.reshape(G.shape[0], -1)
