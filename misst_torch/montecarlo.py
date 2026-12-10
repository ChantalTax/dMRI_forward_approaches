"""Small Monte Carlo reference for spheres and cylinders (for validation only).

Walkers start uniformly in the pore and take Gaussian steps; a step that
would leave the pore is rejected (the walker stays put), which keeps the
uniform density stationary. The bias is of order sqrt(2 D dt_sub) / R, so
use substeps much smaller than the pore. Phase is accumulated with the
gradient of the current waveform interval.
"""

from __future__ import annotations

import torch

from .signal import GAMMA, cylinder_frame


def _uniform_ball(n, d, gen, dtype):
    x = torch.randn(n, d, generator=gen, dtype=dtype)
    x = x / x.norm(dim=1, keepdim=True)
    r = torch.rand(n, 1, generator=gen, dtype=dtype) ** (1.0 / d)
    return x * r


def mc_signal(G, dt, radius, D, geometry="sphere", axis=(0.0, 0.0, 1.0), n_walkers=100_000,
              n_sub=10, seed=0, gamma=GAMMA, dtype=torch.float64):
    """Monte Carlo signal for one waveform G (K, 3). Returns a complex scalar tensor."""
    G = torch.as_tensor(G, dtype=dtype)
    gen = torch.Generator().manual_seed(seed)
    ds = dt / n_sub
    sd = (2 * D * ds) ** 0.5
    if geometry == "sphere":
        x = _uniform_ball(n_walkers, 3, gen, dtype) * radius
        g_loc = G
        n_par = None
    elif geometry == "cylinder":
        e1, e2, n = cylinder_frame(torch.as_tensor(axis, dtype=dtype))
        x = _uniform_ball(n_walkers, 2, gen, dtype) * radius
        g_loc = torch.stack([G @ e1, G @ e2], dim=-1)
        n_par = G @ n
        z = torch.zeros(n_walkers, dtype=dtype)
    else:
        raise ValueError(geometry)
    phase = torch.zeros(n_walkers, dtype=dtype)
    for k in range(G.shape[0]):
        gk = g_loc[k]
        for _ in range(n_sub):
            step = sd * torch.randn(x.shape, generator=gen, dtype=dtype)
            xn = x + step
            inside = (xn * xn).sum(1) <= radius**2
            x_mid = x.clone()
            x = torch.where(inside[:, None], xn, x)
            phase += gamma * ds * (0.5 * (x_mid + x) @ gk)
            if n_par is not None:
                zn = z + sd * torch.randn(n_walkers, generator=gen, dtype=dtype)
                phase += gamma * ds * 0.5 * (z + zn) * n_par[k]
                z = zn
    return torch.exp(-1j * phase).mean()
