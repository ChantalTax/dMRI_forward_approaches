# misst_torch

© 2026 Chantal Tax. All rights reserved. Shared for viewing only; not licensed for reuse or redistribution.

A PyTorch implementation of the matrix formalism used by
[MISST](https://www.nitrc.org/projects/misst/) (Drobnjak, Ianus, Alexander et al.)
for restricted diffusion in **spheres** and **cylinders** under **general gradient waveforms**.
It is written from the published method and MISST v0.95's algorithm. No MISST code is included.
It is batched, runs on GPU, and is differentiable with respect to the waveform, radius, diffusivity and cylinder axis.

## Method

The waveform is sampled in K intervals of length `dt` (piecewise constant). In the Neumann eigenbasis of the pore

```
E = e0ᵀ  R A(G_1)  R A(G_2) … R A(G_K)  e0
R    = diag exp(−D α_n² dt / a²)          diffusion between kicks
A(G) = exp(−i γ dt G·B)                    phase kick of one interval
```

`B = (B_x, B_y, B_z)` are the matrix elements of the position operator. They are computed once for a unit pore and scaled by the radius `a`.
For a cylinder, the transverse part uses the disk basis and the part along the axis is the exact Gaussian factor.

Compared with MISST v0.95, this is the limit that MISST approximates:

| | MISST v0.95 | misst_torch |
|---|---|---|
| kick | `A(gstep)^round(abs(G)/gstep)`, A to first order in q | exact `exp(−iγ dt G·B)` through an eigendecomposition of each `B_c`, no amplitude quantisation |
| time splitting | R A R A … R | same, which is second order in dt because R e0 = e0 (also `method="expm"`: the exact per-interval propagator) |
| basis | first `dimA` modes (default 20) | modes with α ≤ `alpha_max`, or `n_modes`, always ending on a complete multiplet, so a sphere stays rotation invariant |
| derivatives | finite differences | autograd |

`reference.misst_scheme` re-implements MISST's own discretisation in NumPy. The tests check that it converges to the PyTorch result as `gstep → 0`.

## Usage

Units are SI: T/m, s, m, m²/s. Waveforms are *effective* gradients, with the 180° sign flip already applied.

```python
import torch
from misst_torch import Sphere, Cylinder, waveforms as wf

dt = 1e-4
G = wf.pgse(0.1, delta=10e-3, Delta=20e-3, dt=dt, direction=(1, 0, 0))   # (K, 3)

sphere = Sphere()                       # alpha_max=12 (153 modes); Sphere(n_modes=20) ~ MISST dimA
E = sphere(G, dt, radius=5e-6, D=2e-9)  # complex tensor; use E.real or E.abs()

cyl = Cylinder()
E = cyl(G, dt, radius=5e-6, D=2e-9, axis=(0.3, 0.5, 0.8))
```

Leading dimensions broadcast. For example, `G` of shape `(M, K, 3)` together with `axis` of shape `(P, 1, 3)` and radius of shape `(P, 1)` gives a `(P, M)` result.
Use `sphere.to("cuda")` for GPU. MISST's `M × 3K` layout converts with `waveforms.from_misst` and `waveforms.to_misst`.

Waveform helpers: `pgse`, `ogse` (cos, sin, square), `dde`. Any `(…, K, 3)` array works.

## Validation (`pytest misst_torch/tests`)

- Low gradient: −log E agrees with Murday–Cotts (sphere) and Van Gelderen (cylinder) to within 0.2%. These Gaussian-phase formulas are exact to O(G²).
- Narrow pulses: matches the form factors |3 j₁(qR)/(qR)|² and |2 J₁(qR)/(qR)|², including the diffraction zero.
- The split propagator agrees with the exact `expm` propagator. MISST's scheme converges to this code as `gstep → 0`, and at MISST's default gstep the two differ by about 10⁻⁵.
- The sphere is rotation invariant. A gradient along the cylinder axis gives free diffusion.
- Autograd agrees with finite differences for the radius and D.
- A general 3D waveform agrees with Monte Carlo (`misst_torch.montecarlo`) to within 0.015.

Example: `python -m misst_torch.examples.fit_radius` fits the radius and D by gradient descent.

Requires `torch`, `numpy` and `scipy`. SciPy is only used to build the basis.
