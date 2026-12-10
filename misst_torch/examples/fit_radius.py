"""Fit sphere radius and diffusivity to synthetic signals with autograd.

Run from the repository root:  python -m misst_torch.examples.fit_radius
"""

import numpy as np
import torch

from misst_torch import Sphere, waveforms as wf

torch.manual_seed(0)
dt = 1e-4
# protocol: PGSE and OGSE at several amplitudes, in several directions
waves = []
for G in (0.04, 0.08, 0.12, 0.16):
    for d in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
        waves.append(wf.pgse(G, 10e-3, 25e-3, dt, d))
        waves.append(wf.ogse(G * 1.5, 20e-3, 25e-3, dt, n_periods=2, direction=d))
K = max(len(w) for w in waves)
waves = np.stack([np.pad(w, ((0, K - len(w)), (0, 0))) for w in waves])   # (M, K, 3)

sphere = Sphere(alpha_max=10.0)
R_true, D_true = 4e-6, 1.7e-9
with torch.no_grad():
    data = sphere(waves, dt, R_true, D_true).real
    data = data + 0.005 * torch.randn_like(data)

# fit in log-parameters, in microns and um^2/ms for good scaling
logR = torch.tensor(np.log(6.0), requires_grad=True)
logD = torch.tensor(np.log(2.5), requires_grad=True)
opt = torch.optim.Adam([logR, logD], lr=0.05)
for it in range(150):
    opt.zero_grad()
    pred = sphere(waves, dt, logR.exp() * 1e-6, logD.exp() * 1e-9).real
    loss = ((pred - data) ** 2).mean()
    loss.backward()
    opt.step()
    if it % 30 == 0 or it == 149:
        print(f"it {it:3d}  loss {loss.item():.3e}  R = {logR.exp().item():.3f} um  D = {logD.exp().item():.3f} um^2/ms")
print(f"truth: R = {R_true * 1e6:.3f} um, D = {D_true * 1e9:.3f} um^2/ms")
