"""
TV-L1 (own implementation, IPOL / Zach-Chambolle style) vs pretrained FlowNetS
on ACDC cine MRI.

Usage examples
  python flow_compare.py --exp sanity  --acdc_dir ACDC/training --flownet_repo FlowNetPytorch --flownet_ckpt flownets_EPE1.951.pth.tar
  python flow_compare.py --exp main    --acdc_dir ACDC/training --n_patients 10 ...
  python flow_compare.py --exp dice    ...
  python flow_compare.py --exp noise   ...
  python flow_compare.py --exp ablate  ...   (TV-L1 only; FlowNet args not needed)

Flow convention everywhere: flow[...,0]=dx (columns), flow[...,1]=dy (rows),
and I1(x + flow(x)) ~= I0(x).  Images are float32 in [0,1].
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, cv2, nibabel as nib, pandas as pd
from skimage.metrics import structural_similarity as ssim


# ------------------------------------------------------------------ data
def read_info(pdir):
    info = {}
    for line in (pdir / "Info.cfg").read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
    return int(info["ED"]), int(info["ES"])          # 1-indexed frame numbers


def load_patient(pdir, z=None):
    """Returns list of 2D frames (one slice, all time points), ED/ES numbers, ED/ES masks."""
    pdir = Path(pdir)
    vol = nib.load(str(pdir / f"{pdir.name}_4d.nii.gz")).get_fdata()   # (X, Y, Z, T)
    ed, es = read_info(pdir)
    z = vol.shape[2] // 2 if z is None else z
    f = vol[:, :, z, :]
    lo, hi = np.percentile(f, [1, 99.5])
    f = np.clip((f - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)
    frames = [np.ascontiguousarray(f[:, :, t]) for t in range(f.shape[2])]

    def gt(n):
        p = pdir / f"{pdir.name}_frame{n:02d}_gt.nii.gz"
        return nib.load(str(p)).get_fdata()[:, :, z].astype(np.uint8)
    return frames, ed, es, gt(ed), gt(es)


# ------------------------------------------------------------------ TV-L1
def warp(img, flow, interp=cv2.INTER_CUBIC):
    h, w = img.shape[:2]
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, xx + flow[..., 0].astype(np.float32),
                     yy + flow[..., 1].astype(np.float32), interp,
                     borderMode=cv2.BORDER_REPLICATE)


def fgrad(f):                      # forward differences, Neumann boundary
    gx, gy = np.zeros_like(f), np.zeros_like(f)
    gx[:, :-1] = f[:, 1:] - f[:, :-1]
    gy[:-1, :] = f[1:, :] - f[:-1, :]
    return gx, gy


def bdiv(px, py):                  # backward differences = -(adjoint of fgrad)
    dx, dy = np.zeros_like(px), np.zeros_like(py)
    dx[:, 0] = px[:, 0]; dx[:, 1:-1] = px[:, 1:-1] - px[:, :-2]; dx[:, -1] = -px[:, -2]
    dy[0, :] = py[0, :]; dy[1:-1, :] = py[1:-1, :] - py[:-2, :]; dy[-1, :] = -py[-2, :]
    return dx + dy


def tvl1_level(I0, I1, u, lam, theta, tau, warps, iters):
    gy1, gx1 = np.gradient(I1)
    p = np.zeros((2, 2) + I0.shape, np.float32)       # dual var: [component][direction]
    for _ in range(warps):
        I1w = warp(I1, u)
        Ix, Iy = warp(gx1.astype(np.float32), u), warp(gy1.astype(np.float32), u)
        g2 = Ix ** 2 + Iy ** 2 + 1e-6
        rho_c = I1w - I0 - Ix * u[..., 0] - Iy * u[..., 1]
        thr = lam * theta * g2
        for _ in range(iters):
            rho = rho_c + Ix * u[..., 0] + Iy * u[..., 1]
            lo, hi = rho < -thr, rho > thr
            d0 = np.where(lo, lam * theta * Ix, np.where(hi, -lam * theta * Ix, -rho * Ix / g2))
            d1 = np.where(lo, lam * theta * Iy, np.where(hi, -lam * theta * Iy, -rho * Iy / g2))
            v = u + np.stack([d0, d1], -1)             # thresholding step (L1 data term)
            for c in range(2):                          # Chambolle projection (TV term)
                u[..., c] = v[..., c] + theta * bdiv(p[c, 0], p[c, 1])
                gx, gy = fgrad(u[..., c])
                n = 1 + (tau / theta) * np.sqrt(gx ** 2 + gy ** 2)
                p[c, 0] = (p[c, 0] + (tau / theta) * gx) / n
                p[c, 1] = (p[c, 1] + (tau / theta) * gy) / n
    return u


def tvl1(I0, I1, lam=0.15, theta=0.3, tau=0.25, nscales=5, zfactor=0.5, warps=5, iters=20):
    """lam is defined for intensities in [0,255] as in IPOL, so we rescale internally."""
    P0, P1 = [I0.astype(np.float32) * 255], [I1.astype(np.float32) * 255]
    sigma = 0.6 * np.sqrt(1 / zfactor ** 2 - 1)
    for _ in range(1, nscales):
        h, w = P0[-1].shape
        if min(h, w) * zfactor < 16:
            break
        size = (int(round(w * zfactor)), int(round(h * zfactor)))
        for P in (P0, P1):
            P.append(cv2.resize(cv2.GaussianBlur(P[-1], (0, 0), sigma), size, interpolation=cv2.INTER_LINEAR))
    u = None
    for s in reversed(range(len(P0))):
        h, w = P0[s].shape
        if u is None:
            u = np.zeros((h, w, 2), np.float32)
        else:
            ph, pw = u.shape[:2]
            u = cv2.resize(u, (w, h), interpolation=cv2.INTER_LINEAR)
            u[..., 0] *= w / pw; u[..., 1] *= h / ph
        u = tvl1_level(P0[s], P1[s], u, lam, theta, tau, warps, iters)
    return u


# ------------------------------------------------------------------ FlowNetS
class FlowNetS:
    """Wraps the pure-PyTorch FlowNetS from github.com/ClementPinard/FlowNetPytorch
    (no CUDA compilation needed).  NVIDIA flownet2-pytorch needs custom CUDA ops."""
    DIV_FLOW = 20.0

    def __init__(self, repo, ckpt, device=None):
        import torch
        sys.path.insert(0, str(repo))
        import models                                   # from FlowNetPytorch
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        data = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.net = models.__dict__[data["arch"]](data).to(self.dev).eval()

    def __call__(self, I0, I1):
        import torch, torch.nn.functional as F
        h, w = I0.shape
        H, W = int(np.ceil(h / 64) * 64), int(np.ceil(w / 64) * 64)   # needs /64
        mean = np.array([0.411, 0.432, 0.45], np.float32)[:, None, None]

        def prep(I):
            x = cv2.resize(I, (W, H), interpolation=cv2.INTER_LINEAR)
            return torch.from_numpy(np.stack([x] * 3, 0) - mean)
        inp = torch.cat([prep(I0), prep(I1)], 0)[None].float().to(self.dev)
        with torch.no_grad():
            out = self.net(inp)
            out = out[0] if isinstance(out, (tuple, list)) else out
            out = self.DIV_FLOW * F.interpolate(out, (H, W), mode="bilinear", align_corners=False)
        if self.dev == "cuda":
            torch.cuda.synchronize()
        flow = cv2.resize(out[0].permute(1, 2, 0).cpu().numpy(), (w, h))
        flow[..., 0] *= w / W; flow[..., 1] *= h / H
        return flow.astype(np.float32)


# ------------------------------------------------------------------ metrics
def similarity(I0, I1, flow):
    I1w = warp(I1, flow)
    gx, gy = np.gradient(flow[..., 0]), np.gradient(flow[..., 1])
    tv = float(np.mean(np.sqrt(sum(g ** 2 for g in (*gx, *gy)))))
    return dict(mse=float(np.mean((I0 - I1w) ** 2)),
                ssim=float(ssim(I0, I1w, data_range=1.0)),
                flow_tv=tv, mean_mag=float(np.mean(np.linalg.norm(flow, axis=-1))))


def dice(a, b, label):
    a, b = a == label, b == label
    return float(2 * (a & b).sum() / (a.sum() + b.sum() + 1e-8))


def propagate_mask(frames, ed, es, mask_ed, fn):
    """Push the ED mask to ES through consecutive frames using flow from frame t+1 to t.
    Soft (one-hot, bilinear) propagation: sub-pixel flows would round to zero with nearest-neighbour."""
    m = np.stack([(mask_ed == l).astype(np.float32) for l in range(4)], -1)
    t, step = ed, (1 if es > ed else -1)
    while t != es:
        nxt = t + step
        flow = fn(frames[nxt - 1], frames[t - 1])        # I_t(x+u) ~= I_{t+1}(x)
        m = np.stack([warp(m[..., k], flow, interp=cv2.INTER_LINEAR) for k in range(4)], -1)
        t = nxt
    return m.argmax(-1).astype(np.uint8)


def rician(I, sigma, rng):
    return np.sqrt((I + rng.normal(0, sigma, I.shape)) ** 2 + rng.normal(0, sigma, I.shape) ** 2).astype(np.float32)


# ------------------------------------------------------------------ experiments
def timed(fn, a, b):
    t0 = time.perf_counter(); f = fn(a, b); return f, time.perf_counter() - t0


def exp_sanity(methods, patients):
    frames, *_ = load_patient(patients[0])
    I0 = frames[0]
    true = np.zeros(I0.shape + (2,), np.float32); true[..., 0], true[..., 1] = 3.0, -2.0
    I1 = warp(I0, -true)                                   # I1(x) = I0(x - f)  =>  I1(x+f) = I0(x)
    for name, fn in methods.items():
        f = fn(I0, I1)
        epe = np.linalg.norm(f - true, axis=-1).mean()
        print(f"{name:10s} EPE vs known translation (3,-2): {epe:.3f}  mean flow={f.reshape(-1,2).mean(0)}")


def exp_main(methods, patients, out):
    rows = []
    for pd_ in patients:
        frames, *_ = load_patient(pd_)
        for t in range(len(frames) - 1):
            for name, fn in methods.items():
                f, dt = timed(fn, frames[t], frames[t + 1])
                rows.append(dict(patient=pd_.name, t=t, method=name, time_s=dt,
                                 **similarity(frames[t], frames[t + 1], f)))
        print("done", pd_.name)
    df = pd.DataFrame(rows); df.to_csv(out / "main.csv", index=False)
    print(df.groupby("method")[["mse", "ssim", "flow_tv", "mean_mag", "time_s"]].agg(["mean", "std"]).to_string())


def exp_dice(methods, patients, out):
    rows = []
    for pd_ in patients:
        frames, ed, es, m_ed, m_es = load_patient(pd_)
        for name, fn in methods.items():
            m = propagate_mask(frames, ed, es, m_ed, fn)
            for lab, ln in [(1, "RV"), (2, "MYO"), (3, "LV")]:
                rows.append(dict(patient=pd_.name, method=name, label=ln, dice=dice(m, m_es, lab)))
    df = pd.DataFrame(rows); df.to_csv(out / "dice.csv", index=False)
    print(df.pivot_table(index="label", columns="method", values="dice", aggfunc="mean").to_string())


def exp_noise(methods, patients, out, sigmas=(0, 0.02, 0.05, 0.1)):
    rng, rows = np.random.default_rng(0), []
    for pd_ in patients:
        frames, *_ = load_patient(pd_)
        for t in range(0, len(frames) - 1, 4):
            for s in sigmas:
                n0 = rician(frames[t], s, rng) if s else frames[t]
                n1 = rician(frames[t + 1], s, rng) if s else frames[t + 1]
                for name, fn in methods.items():
                    f = fn(n0, n1)                                    # flow from noisy pair
                    rows.append(dict(sigma=s, method=name, **similarity(frames[t], frames[t + 1], f)))  # scored on clean
    df = pd.DataFrame(rows); df.to_csv(out / "noise.csv", index=False)
    print(df.groupby(["sigma", "method"])[["mse", "ssim", "flow_tv"]].mean().to_string())


def exp_ablate(patients, out):
    rows = []
    frames, *_ = load_patient(patients[0])
    pairs = [(frames[t], frames[t + 1]) for t in range(0, len(frames) - 1, 3)]
    grid = [dict(lam=l, warps=w, nscales=s) for l in (0.05, 0.15, 0.5)
            for w in (1, 3, 5) for s in (1, 3, 5)]
    for g in grid:
        for I0, I1 in pairs:
            f, dt = timed(lambda a, b: tvl1(a, b, **g), I0, I1)
            rows.append(dict(**g, time_s=dt, **similarity(I0, I1, f)))
    df = pd.DataFrame(rows); df.to_csv(out / "ablate.csv", index=False)
    print(df.groupby(["lam", "warps", "nscales"])[["mse", "ssim", "flow_tv", "time_s"]].mean().to_string())


def exp_synth(methods, patients, out, noise=0.02, margin=8):
    """TRUE end-point error on synthetic known deformations of real ACDC frames.
    Same pairs for every method. 'none' (zero flow) gives the mean true motion magnitude."""
    import synth_flow as sf
    rng, rows = np.random.default_rng(0), []
    mags = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
    for pd_ in patients:
        frames, *_ = load_patient(pd_)
        for t in (0, len(frames) // 3, 2 * len(frames) // 3):
            I0 = frames[t]
            for style in ("smooth", "boundary"):
                for d in mags:
                    I1, u = sf.make_pair(I0, rng, d, style)
                    u = np.transpose(u, (1, 2, 0))                      # (H, W, 2): dx, dy
                    a, b = sf.add_rician(I0, noise, rng), sf.add_rician(I1, noise, rng)
                    sl = (slice(margin, -margin), slice(margin, -margin))
                    for name, fn in methods.items():
                        f = fn(a, b)
                        rows.append(dict(patient=pd_.name, t=t, style=style, mag=d, method=name,
                                         epe=float(np.linalg.norm(f - u, axis=-1)[sl].mean()),
                                         true_mag=float(np.linalg.norm(u, axis=-1)[sl].mean())))
        print("done", pd_.name)
    df = pd.DataFrame(rows); df.to_csv(out / "synth.csv", index=False)
    for st in ("smooth", "boundary"):
        print(f"\nMean EPE (px), {st} deformations, noise sigma={noise}")
        print(df[df["style"] == st].pivot_table(index="mag", columns="method", values="epe").round(4).to_string())
    print("\nOverall mean EPE (px):")
    print(df.groupby(["style", "method"]).epe.mean().unstack().round(4).to_string())


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["sanity", "main", "dice", "noise", "ablate", "synth"])
    ap.add_argument("--acdc_dir", required=True)
    ap.add_argument("--n_patients", type=int, default=5)
    ap.add_argument("--flownet_repo"); ap.add_argument("--flownet_ckpt")
    ap.add_argument("--flownet_ft_ckpt", help="fine-tuned FlowNetS checkpoint (from finetune_flownets.py)")
    ap.add_argument("--flownet_sup_ckpt", help="supervised FlowNetS checkpoint (from finetune_supervised.py)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    patients = sorted(p for p in Path(a.acdc_dir).glob("patient*") if p.is_dir())[: a.n_patients]

    methods = {"none": lambda x, y: np.zeros(x.shape + (2,), np.float32), "tvl1": tvl1}
    if a.flownet_repo and a.flownet_ckpt:
        methods["flownets"] = FlowNetS(a.flownet_repo, a.flownet_ckpt)
    if a.flownet_repo and a.flownet_ft_ckpt:
        methods["flownets_ft"] = FlowNetS(a.flownet_repo, a.flownet_ft_ckpt)
    if a.flownet_repo and a.flownet_sup_ckpt:
        methods["flownets_sup"] = FlowNetS(a.flownet_repo, a.flownet_sup_ckpt)

    if a.exp == "sanity": exp_sanity({k: v for k, v in methods.items() if k != "none"}, patients)
    elif a.exp == "main": exp_main(methods, patients, out)
    elif a.exp == "dice": exp_dice(methods, patients, out)
    elif a.exp == "noise": exp_noise(methods, patients, out)
    elif a.exp == "ablate": exp_ablate(patients, out)
    elif a.exp == "synth": exp_synth(methods, patients, out)
