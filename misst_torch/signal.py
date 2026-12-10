"""Matrix-formalism signal for spheres and cylinders under general gradient waveforms.

This follows the scheme of MISST (Drobnjak et al. 2010, 2011; Ianus et al.
2012): the waveform is cut into K intervals of length dt and the signal is

    E = S^T  R A(G_1)  R A(G_2) ... R A(G_K)  S,

where, in the Neumann eigenbasis of the pore,

    R          = diag exp(-D lambda_n dt)           (diffusion between kicks)
    A(G)       = exp(-i gamma dt G . B)             (phase kick of one interval)
    S          = e_0                                (uniform start, total signal)

and B = (B_x, B_y, B_z) are the matrix elements of the position operator.

Differences from MISST v0.95, all in the direction of "the limit MISST
approximates":

* MISST writes A for a small unit gradient gstep as I + i q B (first order in
  q) and builds A(G) as A^round(|G|/gstep). Here A(G) is applied exactly
  through an eigendecomposition of each B_c, so there is no amplitude
  quantisation and no first-order error.
* Time splitting is MISST's ordering R A R A ... R. Because R e_0 = e_0,
  this equals the symmetric (Strang) splitting R^1/2 A R^1/2 per interval
  and is second order in dt. ``method="expm"`` instead uses the exact
  propagator exp(-dt (D Lambda + i gamma G . B)) of a piecewise-constant
  gradient; it is slower and meant for checks.
* The basis is truncated at complete degenerate multiplets (all m for a given
  eigenvalue), so a sphere stays rotation invariant.

Everything is batched and differentiable with respect to the waveform, the
radius, the diffusivity and the cylinder axis.

Units are SI: G in T/m, dt in s, radius in m, D in m^2/s.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .basis import Basis, ball_basis, disk_basis

GAMMA = 2.675987e8  # rad s^-1 T^-1, the value MISST uses


# ---------------------------------------------------------------- helpers

def _truncate(basis: Basis, n_modes: int | None) -> Basis:
    """Keep the first n_modes modes, extended to the end of a degenerate multiplet."""
    if n_modes is None or n_modes >= basis.n_modes:
        return basis
    n = n_modes
    while n < basis.n_modes and abs(basis.alpha[n] - basis.alpha[n - 1]) < 1e-9:
        n += 1
    return Basis(alpha=basis.alpha[:n], B=basis.B[:, :n, :n], labels=basis.labels[:n])


def _as_tensor(x, dtype, device):
    return torch.as_tensor(x, dtype=dtype, device=device)


def _zero_runs(zero: torch.Tensor):
    """Split step indices into runs: [(start, stop, is_zero), ...]."""
    z = zero.tolist()
    runs, start = [], 0
    for k in range(1, len(z) + 1):
        if k == len(z) or z[k] != z[start]:
            runs.append((start, k, z[start]))
            start = k
    return runs


def b_matrix_free(G: torch.Tensor, dt: float, gamma: float = GAMMA) -> torch.Tensor:
    """gamma^2 integral F(t) F(t)^T dt with F(t) = integral_0^t G, for piecewise-constant G.

    G has shape (..., K, d); returns (..., d, d). F is linear within an interval,
    so the integral is exact: dt * (F0 F0 + (F0 F1 + F1 F0)/2 + F1 F1) / 3.
    """
    F1 = torch.cumsum(G, dim=-2) * dt
    F0 = F1 - G * dt
    outer = lambda a, b: a.unsqueeze(-1) * b.unsqueeze(-2)
    M = outer(F0, F0) + 0.5 * (outer(F0, F1) + outer(F1, F0)) + outer(F1, F1)
    return gamma**2 * dt / 3.0 * M.sum(dim=-3)


def free_signal(G, dt, D, gamma: float = GAMMA):
    """Free (Gaussian) diffusion: exp(-trace(b) D) with b from :func:`b_matrix_free`."""
    G = torch.as_tensor(G)
    b = b_matrix_free(G, dt, gamma)
    return torch.exp(-torch.diagonal(b, dim1=-2, dim2=-1).sum(-1) * torch.as_tensor(D, dtype=b.dtype))


# ---------------------------------------------------------------- core

class _RestrictedPore(torch.nn.Module):
    """Shared machinery for a pore with a d-dimensional Neumann eigenbasis."""

    dim: int

    def __init__(self, basis: Basis, dtype=torch.float64, gamma: float = GAMMA):
        super().__init__()
        self.gamma = float(gamma)
        self.basis = basis
        B = basis.B
        # eigendecomposition of each dimensionless position matrix
        evals, evecs = [], []
        for c in range(B.shape[0]):
            w, V = np.linalg.eigh(B[c])
            evals.append(w)
            evecs.append(V)
        # transfers: mode -> eig_0 -> eig_1 -> ... -> eig_{d-1} -> mode
        T = [evecs[0].T]
        for c in range(1, len(evecs)):
            T.append(evecs[c].T @ evecs[c - 1])
        T.append(evecs[-1])
        cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        self.register_buffer("alpha2", torch.as_tensor(basis.alpha**2, dtype=dtype))
        self.register_buffer("b_eig", torch.as_tensor(np.stack(evals), dtype=dtype))
        self.register_buffer("T", torch.as_tensor(np.stack(T), dtype=cdtype))
        self.register_buffer("B", torch.as_tensor(B, dtype=dtype))

    @property
    def n_modes(self) -> int:
        return self.alpha2.numel()

    # ---- propagation of the restricted part --------------------------------
    def _propagate(self, g, dt, radius, D, method):
        """g: (Bt, K, d) gradient in the pore frame; radius, D: (Bt,). Returns (Bt,) complex."""
        Bt, K, d = g.shape
        rdtype = self.alpha2.dtype
        cdtype = self.T.dtype
        lam = self.alpha2 / radius[:, None] ** 2                     # (Bt, N)
        Dlam = D[:, None] * lam
        v = torch.zeros(Bt, self.n_modes, dtype=cdtype, device=g.device)
        v[:, 0] = 1.0

        if method == "expm":
            Lam = torch.diag_embed(Dlam).to(cdtype)
            for k in range(K):
                GB = torch.einsum("bc,cnm->bnm", g[:, k] * radius[:, None], self.B).to(cdtype)
                P = torch.linalg.matrix_exp(-dt * (Lam + 1j * self.gamma * GB))
                v = torch.einsum("bnm,bm->bn", P, v)
            return v[:, 0]

        if method != "split":
            raise ValueError(f"unknown method {method!r}; use 'split' or 'expm'")
        zero = (g == 0).all(dim=2).all(dim=0)                        # (K,) steps with no gradient anywhere
        Rfull = torch.exp(-dt * Dlam)
        Tt = self.T.transpose(-1, -2)                                # right-multiplication form
        phase_scale = -self.gamma * dt * radius[:, None]             # (Bt, 1)

        for start, stop, is_zero in _zero_runs(zero):
            if is_zero:
                v = v * torch.exp(-(stop - start) * dt * Dlam)
                continue
            for k in range(start, stop):
                v = v @ Tt[0]
                for c in range(d):
                    ph = torch.exp(1j * (phase_scale * g[:, k, c, None]) * self.b_eig[c])
                    v = (v * ph) @ Tt[c + 1]
                v = v * Rfull
        return v[:, 0]


def _flatten_batch(*tensors_and_trailing):
    """Broadcast leading (batch) dims; trailing dims given per tensor. Returns flat views + shape."""
    shapes = [t.shape[: t.dim() - n] for t, n in tensors_and_trailing]
    batch = torch.broadcast_shapes(*shapes)
    out = []
    for t, n in tensors_and_trailing:
        trailing = t.shape[t.dim() - n:]
        out.append(t.expand(torch.Size([*batch, *trailing])).reshape(-1, *trailing))
    return out, batch


class Sphere(_RestrictedPore):
    """Impermeable sphere with reflecting wall.

    Parameters
    ----------
    alpha_max : keep modes with dimensionless root alpha <= alpha_max.
    n_modes : alternatively keep the first n_modes (like MISST's ``dimA``),
        rounded up to a complete multiplet.
    """

    dim = 3

    def __init__(self, alpha_max: float = 12.0, n_modes: int | None = None, dtype=torch.float64, gamma: float = GAMMA):
        super().__init__(_truncate(ball_basis(float(alpha_max)), n_modes), dtype=dtype, gamma=gamma)

    def forward(self, G, dt, radius, D, method: str = "split"):
        """Signal for waveforms G (..., K, 3) [T/m], step dt [s], radius [m], D [m^2/s].

        Leading dimensions of G, radius and D broadcast. Returns a complex tensor
        of the broadcast batch shape (normalised: 1 at zero gradient).
        """
        dtype = self.alpha2.dtype
        dev = self.alpha2.device
        G = _as_tensor(G, dtype, dev)
        radius = _as_tensor(radius, dtype, dev)
        D = _as_tensor(D, dtype, dev)
        (Gf, Rf, Df), batch = _flatten_batch((G, 2), (radius, 0), (D, 0))
        E = self._propagate(Gf, float(dt), Rf, Df, method)
        return E.reshape(batch)

    signal = forward


def cylinder_frame(axis: torch.Tensor):
    """Orthonormal (e1, e2) perpendicular to unit axis n, smooth in n (as in MISST / Ozarslan 2010).

    e1 = R x, e2 = R y with R the rotation taking z to n about z x n. The
    sign of n is irrelevant for a cylinder, so n is flipped to the upper
    hemisphere to stay away from the singularity at n = -z.
    """
    n = axis / axis.norm(dim=-1, keepdim=True)
    n = torch.where(n[..., 2:3] < 0, -n, n)
    nx, ny, nz = n.unbind(-1)
    c = 1.0 / (1.0 + nz)
    e1 = torch.stack([1 - nx * nx * c, -nx * ny * c, -nx], dim=-1)
    e2 = torch.stack([-nx * ny * c, 1 - ny * ny * c, -ny], dim=-1)
    return e1, e2, n


class Cylinder(_RestrictedPore):
    """Impermeable infinite cylinder: restricted disk across, free diffusion along the axis.

    Parameters as for :class:`Sphere`.
    """

    dim = 2

    def __init__(self, alpha_max: float = 20.0, n_modes: int | None = None, dtype=torch.float64, gamma: float = GAMMA):
        super().__init__(_truncate(disk_basis(float(alpha_max)), n_modes), dtype=dtype, gamma=gamma)

    def forward(self, G, dt, radius, D, axis=(0.0, 0.0, 1.0), method: str = "split"):
        """Signal for waveforms G (..., K, 3), cylinder axis (..., 3), radius, D.

        Leading dimensions broadcast, so e.g. G of shape (M, K, 3) with axis of
        shape (P, 1, 3) gives a (P, M) result. Returns a complex tensor.
        """
        dtype = self.alpha2.dtype
        dev = self.alpha2.device
        G = _as_tensor(G, dtype, dev)
        radius = _as_tensor(radius, dtype, dev)
        D = _as_tensor(D, dtype, dev)
        axis = _as_tensor(axis, dtype, dev)
        (Gf, Rf, Df, Af), batch = _flatten_batch((G, 2), (radius, 0), (D, 0), (axis, 1))
        e1, e2, n = cylinder_frame(Af)
        g_perp = torch.stack([(Gf * e1[:, None]).sum(-1), (Gf * e2[:, None]).sum(-1)], dim=-1)
        g_par = (Gf * n[:, None]).sum(-1, keepdim=True)
        b_par = b_matrix_free(g_par, float(dt), self.gamma)[..., 0, 0]
        E_par = torch.exp(-b_par * Df)
        E_perp = self._propagate(g_perp, float(dt), Rf, Df, method)
        return (E_par * E_perp).reshape(batch)

    signal = forward
