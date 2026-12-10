import numpy as np
import pytest
import torch

from misst_torch import Cylinder, GAMMA, Sphere, ball_basis, disk_basis, free_signal, reference as ref, waveforms as wf
from misst_torch.montecarlo import mc_signal

D, R, DT = 2e-9, 5e-6, 1e-4


@pytest.fixture(scope="module")
def sph():
    return Sphere()


@pytest.fixture(scope="module")
def cyl():
    return Cylinder()


def test_basis_second_moments():
    # sum_n B_0n^2 = <x^2> over the pore: R^2/4 (disk), R^2/5 (ball)
    assert np.allclose((disk_basis(20.0).B[:, 0] ** 2).sum(-1), 0.25, atol=1e-4)
    assert np.allclose((ball_basis(12.0).B[:, 0] ** 2).sum(-1), 0.2, atol=2e-4)


@pytest.mark.parametrize("delta,Delta", [(10e-3, 20e-3), (3e-3, 40e-3), (20e-3, 25e-3)])
def test_low_gradient_matches_gpd(sph, cyl, delta, Delta):
    G = 0.02
    w = wf.pgse(G, delta, Delta, DT)
    Es = sph(w, DT, R, D).real.item()
    Ec = cyl(w, DT, R, D).real.item()
    # GPD is exact to O(G^2): compare -log E
    assert np.log(Es) == pytest.approx(np.log(ref.gpd_pgse_sphere(G, delta, Delta, R, D)), rel=2e-3)
    assert np.log(Ec) == pytest.approx(np.log(ref.gpd_pgse_cylinder(G, delta, Delta, R, D)), rel=2e-3)


def test_narrow_pulse_limit(sph, cyl):
    dt, delta, Delta, qR = 1e-6, 10e-6, 60e-3, 2.0
    G = qR / R / GAMMA / delta
    w = wf.pgse(G, delta, Delta, dt)
    assert sph(w, dt, R, D).real.item() == pytest.approx(ref.narrow_pulse_sphere(qR / R, R), abs=2e-3)
    assert cyl(w, dt, R, D).real.item() == pytest.approx(ref.narrow_pulse_cylinder(qR / R, R), abs=2e-3)


def test_split_matches_expm():
    s = Sphere(n_modes=30)
    c = Cylinder(n_modes=30)
    w = wf.dde(0.15, 6e-3, 12e-3, 3e-3, 2e-4, (1, 0, 0), (0, 1, 1))
    assert abs(s(w, 2e-4, R, D) - s(w, 2e-4, R, D, method="expm")) < 3e-4
    assert abs(c(w, 2e-4, R, D, axis=(1, 1, 0)) - c(w, 2e-4, R, D, axis=(1, 1, 0), method="expm")) < 3e-4


def test_misst_scheme_converges_to_torch():
    s = Sphere(n_modes=20)
    w = wf.dde(0.15, 8e-3, 15e-3, 5e-3, DT, (1, 0, 0), (0, 1, 1))
    E = s(w, DT, R, D).real.item()
    errs = [abs(ref.misst_scheme(s, w, DT, R, D, gs).real - E) for gs in (4e-4, 1e-4)]
    assert errs[0] < 1e-4 and errs[1] < errs[0]


def test_sphere_rotation_invariant(sph):
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(4, 3))
    w = np.stack([wf.pgse(0.2, 8e-3, 20e-3, DT, d) for d in dirs])
    E = sph(w, DT, R, D).real
    assert torch.allclose(E, E[0].expand_as(E), atol=1e-6)


def test_cylinder_parallel_is_free_and_broadcasts(cyl):
    w = wf.pgse(0.1, 8e-3, 20e-3, DT, (0, 0, 1))
    assert cyl(w, DT, R, D).real.item() == pytest.approx(free_signal(torch.as_tensor(w), DT, D).item(), rel=1e-10)
    # (P orientations, 1) x (M waveforms) x radii broadcasting
    waves = np.stack([wf.pgse(0.1, 8e-3, 20e-3, DT, d) for d in [(1, 0, 0), (0, 1, 0)]])
    axes = torch.tensor([[0.0, 0, 1], [1.0, 0, 0], [0.0, 1, 1]])[:, None, :]
    E = cyl(waves, DT, R, D, axis=axes)
    assert E.shape == (3, 2)
    radii = torch.tensor([2e-6, 4e-6, 6e-6])[:, None]
    assert cyl(waves, DT, radii, D).shape == (3, 2)


def test_autograd_matches_finite_difference(sph, cyl):
    w = wf.pgse(0.1, 8e-3, 20e-3, DT, (1, 0.5, 0.2))
    for pore, kw in [(sph, {}), (cyl, {"axis": torch.tensor([0.3, 0.2, 0.9], dtype=torch.float64)})]:
        r = torch.tensor(R, dtype=torch.float64, requires_grad=True)
        d = torch.tensor(D, dtype=torch.float64, requires_grad=True)
        E = pore(w, DT, r, d, **kw).real
        gr, gd = torch.autograd.grad(E, (r, d))
        h = 1e-4
        fr = (pore(w, DT, R * (1 + h), D, **kw).real - pore(w, DT, R * (1 - h), D, **kw).real) / (2 * h * R)
        fd = (pore(w, DT, R, D * (1 + h), **kw).real - pore(w, DT, R, D * (1 - h), **kw).real) / (2 * h * D)
        assert gr.item() == pytest.approx(fr.item(), rel=1e-5)
        assert gd.item() == pytest.approx(fd.item(), rel=1e-5)


def test_against_monte_carlo(sph, cyl):
    K = 120
    t = np.arange(K)
    w = np.stack([np.sin(2 * np.pi * f * t / K + p) for f, p in [(1, 0), (2, 1), (3, 2)]], 1) * 0.12
    w -= w.mean(0)
    axis = (0.3, 0.5, 0.8)
    assert abs(sph(w, DT, R, D) - mc_signal(w, DT, R, D, "sphere", n_walkers=40000, n_sub=8)) < 0.015
    assert abs(cyl(w, DT, R, D, axis=axis) - mc_signal(w, DT, R, D, "cylinder", axis, n_walkers=40000, n_sub=8)) < 0.015
