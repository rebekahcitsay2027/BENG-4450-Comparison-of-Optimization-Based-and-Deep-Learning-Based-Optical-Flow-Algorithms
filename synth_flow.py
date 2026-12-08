"""
Synthetic image pairs with EXACT ground-truth flow, made from one real frame.
numpy + scipy only (shared by finetune_supervised.py and flow_compare.py --exp synth).

Convention (same as everywhere else):  I1(x + u(x)) = I0(x)
  u has shape (2, H, W); u[0] = dx (columns), u[1] = dy (rows).

Construction: pick a smooth field w on I1's grid and set I1(y) = I0(y - w(y)).
The flow on I0's grid is then the fixed point of  u(x) = w(x + u(x)),
found by a few iterations (converges when |grad w| < 1, which the generators ensure).

Styles
  "smooth"   : smooth random field + local radial contraction/expansion + small twist
               + small global drift (cardiac-like, no sharp motion boundaries). Used for training.
  "boundary" : an ellipse that moves differently from the background across a sharp-ish edge
               (tests motion-boundary preservation). Evaluation only.
d = nominal displacement magnitude in pixels.
"""
import numpy as np
from scipy.ndimage import map_coordinates


def _grid(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return yy, xx


def sample(img, x, y):
    """img(y, x) with bilinear interpolation, border replicated."""
    return map_coordinates(img, [y, x], order=1, mode="nearest").astype(np.float32)


def _upsample(c, h, w):
    g = c.shape[-1]
    yy, xx = np.meshgrid(np.linspace(0, g - 1, h), np.linspace(0, g - 1, w), indexing="ij")
    return map_coordinates(c, [yy, xx], order=3, mode="nearest").astype(np.float32)


def smooth_style(h, w, rng, d):
    g = int(rng.integers(3, 8))
    f = np.stack([_upsample(rng.standard_normal((g, g)), h, w) for _ in range(2)])
    f *= rng.uniform(0.3, 1.0) * d / (np.abs(f).max() + 1e-8)
    yy, xx = _grid(h, w)
    cy, cx = h / 2 + rng.uniform(-0.1, 0.1) * h, w / 2 + rng.uniform(-0.1, 0.1) * w
    R = rng.uniform(0.12, 0.30) * min(h, w)
    dy, dx = yy - cy, xx - cx
    gau = np.exp(-(dx ** 2 + dy ** 2) / (2 * R ** 2))
    norm = R * np.exp(-0.5)                              # |r * gau| peaks at r = R with value norm
    k, kt = rng.uniform(-1, 1) * d / norm, rng.uniform(-0.5, 0.5) * d / norm
    f[0] += k * dx * gau - kt * dy * gau                 # radial + twist
    f[1] += k * dy * gau + kt * dx * gau
    f += (rng.uniform(-0.3, 0.3, 2) * d)[:, None, None].astype(np.float32)
    return f.astype(np.float32)


def boundary_style(h, w, rng, d):
    yy, xx = _grid(h, w)
    cy, cx = h / 2 + rng.uniform(-0.1, 0.1) * h, w / 2 + rng.uniform(-0.1, 0.1) * w
    ay, ax = rng.uniform(0.15, 0.30) * h, rng.uniform(0.15, 0.30) * w
    rho = np.sqrt(((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2)
    width = max(2.5, 1.2 * d)                            # keeps |grad w| < 1 so inversion converges
    inside = 0.5 * (1 - np.tanh((rho - 1) * min(ax, ay) / width))
    ang_in, ang_out = rng.uniform(0, 2 * np.pi, 2)
    v_in = d * np.array([np.cos(ang_in), np.sin(ang_in)])
    v_out = 0.3 * d * np.array([np.cos(ang_out), np.sin(ang_out)])
    return np.stack([v_out[k] + (v_in[k] - v_out[k]) * inside for k in range(2)]).astype(np.float32)


def make_pair(I0, rng, d, style="smooth", iters=None):
    """I0: (H, W) float32.  Returns I1 (H, W) and ground-truth flow u (2, H, W)."""
    h, w = I0.shape
    wf = (smooth_style if style == "smooth" else boundary_style)(h, w, rng, d)
    yy, xx = _grid(h, w)
    I1 = sample(I0, xx - wf[0], yy - wf[1])
    iters = iters or (6 if style == "smooth" else 14)
    u = wf.copy()
    for _ in range(iters):
        x2, y2 = xx + u[0], yy + u[1]
        u = np.stack([sample(wf[0], x2, y2), sample(wf[1], x2, y2)])
    return I1, u.astype(np.float32)


def add_rician(I, sigma, rng):
    if sigma <= 0:
        return I.astype(np.float32)
    return np.sqrt((I + rng.normal(0, sigma, I.shape)) ** 2 + rng.normal(0, sigma, I.shape) ** 2).astype(np.float32)
