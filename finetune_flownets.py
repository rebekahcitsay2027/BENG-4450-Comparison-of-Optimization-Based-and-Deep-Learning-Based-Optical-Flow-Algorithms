"""
Self-supervised fine-tuning of a pretrained FlowNetS on ACDC cine MRI.

No ground-truth flow exists for ACDC, so the network is trained to minimise
  L = sum_s w_s * [ Charbonnier(I0 - warp(I1, flow_s)) + alpha * EdgeAwareSmoothness(flow_s) ]
over the network's multi-scale outputs (plus an extra full-resolution term).
ACDC labels are never used, so Dice on held-out patients stays a fair test.

Patient split (sorted by name):  first --n_test  -> held out, NEVER loaded here
                                 next  --n_train -> training
                                 next  --n_val   -> validation
Default: 001-010 test, 011-045 train, 046-050 val.

Smoke test (1-2 minutes):
  python finetune_flownets.py --acdc_dir ACDC\\training --flownet_repo FlowNetPytorch ^
      --init_ckpt FlowNetPytorch\\weights\\flownets_EPE1.951.pth --n_train 2 --n_val 1 ^
      --epochs 1 --iters_per_epoch 5
Real run: same command without the last three arguments.

Output checkpoint has the same format as the pretrained one, so it loads with
flow_compare.py via --flownet_ft_ckpt.

ASSUMPTION (check on first run): in train mode the Pinard FlowNetS returns a tuple
of flows at 1/4, 1/8, 1/16, 1/32, 1/64 resolution, each in (full-res pixels / 20).
"""
import argparse, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib, torch, torch.nn.functional as F

DIV_FLOW = 20.0
MEAN = (0.411, 0.432, 0.45)
LEVEL_W = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125]   # [full-res upsampled, then 1/4 ... 1/64]


# ------------------------------------------------------------------ data
class ACDCPairs(torch.utils.data.Dataset):
    """All (slice, t) frame pairs of the given patients, held in memory as float16."""

    def __init__(self, pdirs, crop, max_stride, train):
        self.crop, self.max_stride, self.train = crop, max_stride, train
        self.vols, self.index = [], []
        for p in pdirs:
            v = nib.load(str(p / f"{p.name}_4d.nii.gz")).get_fdata().astype(np.float32)   # X,Y,Z,T
            v = np.transpose(v, (2, 3, 0, 1))                                              # Z,T,X,Y
            for z in range(v.shape[0]):          # same per-slice normalisation as flow_compare.load_patient
                lo, hi = np.percentile(v[z], [1, 99.5])
                v[z] = np.clip((v[z] - lo) / (hi - lo + 1e-8), 0, 1)
            self.vols.append(v.astype(np.float16))
            Z, T = v.shape[:2]
            self.index += [(len(self.vols) - 1, z, t) for z in range(Z) for t in range(T - 1)]
        print(f"{'train' if train else 'val'}: {len(pdirs)} patients, {len(self.index)} frame pairs")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        pi, z, t = self.index[i]
        v = self.vols[pi]; T = v.shape[1]
        k = random.randint(1, self.max_stride) if self.train else 1       # temporal-stride augmentation
        t2 = t + k if t + k < T else max(t - k, 0)
        a = torch.from_numpy(v[z, t].astype(np.float32))[None, None]
        b = torch.from_numpy(v[z, t2].astype(np.float32))[None, None]
        if self.train and random.random() < 0.5:                          # random temporal reversal
            a, b = b, a
        c = self.crop
        H, W = a.shape[-2:]
        s = random.uniform(1.0, 2.0) if self.train else 1.0               # random zoom (larger motion in pixels)
        nh, nw = max(int(round(H * s)), c), max(int(round(W * s)), c)
        if (nh, nw) != (H, W):
            a = F.interpolate(a, size=(nh, nw), mode="bilinear", align_corners=False)
            b = F.interpolate(b, size=(nh, nw), mode="bilinear", align_corners=False)
        H, W = nh, nw
        if self.train:                                                    # random crop, jittered around the centre
            y = int(np.clip((H - c) // 2 + random.randint(-H // 8, H // 8), 0, H - c))
            x = int(np.clip((W - c) // 2 + random.randint(-W // 8, W // 8), 0, W - c))
        else:
            y, x = (H - c) // 2, (W - c) // 2
        a, b = a[..., y:y + c, x:x + c], b[..., y:y + c, x:x + c]
        if self.train:
            r = random.randint(0, 3)                                      # same rotation / flip for both frames
            a, b = torch.rot90(a, r, (2, 3)), torch.rot90(b, r, (2, 3))
            if random.random() < 0.5:
                a, b = a.flip(3), b.flip(3)
            gain, gam = random.uniform(0.8, 1.2), random.uniform(0.8, 1.25)   # intensity augmentation
            a = (a * gain).clamp(0, 1) ** gam
            b = (b * gain).clamp(0, 1) ** gam
        return a[0].contiguous(), b[0].contiguous()                      # clean frames, (1, c, c)


def rician(x, sigma):
    return torch.sqrt((x + torch.randn_like(x) * sigma) ** 2 + (torch.randn_like(x) * sigma) ** 2)


def noise_sigma(B, dev, max_sigma=0.1, p=0.5):
    """One sigma per pair; zero for a random half of the batch."""
    return torch.rand(B, 1, 1, 1, device=dev) * max_sigma * (torch.rand(B, 1, 1, 1, device=dev) < p).float()


def make_input(x0, x1):
    m = torch.tensor(MEAN, device=x0.device).view(1, 3, 1, 1)
    return torch.cat([x0.expand(-1, 3, -1, -1) - m, x1.expand(-1, 3, -1, -1) - m], 1)


# ------------------------------------------------------------------ loss
def warp_t(img, flow):
    """Backward warp: out(x) = img(x + flow(x)); flow in pixels, flow[:,0]=dx, flow[:,1]=dy."""
    B, _, H, W = img.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=img.device, dtype=img.dtype),
                            torch.arange(W, device=img.device, dtype=img.dtype), indexing="ij")
    gx = 2 * (xs + flow[:, 0]) / max(W - 1, 1) - 1
    gy = 2 * (ys + flow[:, 1]) / max(H - 1, 1) - 1
    return F.grid_sample(img, torch.stack([gx, gy], -1), mode="bilinear",
                         padding_mode="border", align_corners=True)


def charb(x, eps=1e-3):
    return torch.sqrt(x * x + eps * eps)


def smoothness(flow, img, k=10.0):
    """First-order flow smoothness, down-weighted across image edges (keeps motion boundaries)."""
    dxf, dyf = flow[..., :, 1:] - flow[..., :, :-1], flow[..., 1:, :] - flow[..., :-1, :]
    dxi = (img[..., :, 1:] - img[..., :, :-1]).abs().mean(1, keepdim=True)
    dyi = (img[..., 1:, :] - img[..., :-1, :]).abs().mean(1, keepdim=True)
    return (charb(dxf) * torch.exp(-k * dxi)).mean() + (charb(dyf) * torch.exp(-k * dyi)).mean()


def multiscale_loss(outs, x0, x1, alpha):
    outs = list(outs) if isinstance(outs, (tuple, list)) else [outs]
    H, W = x0.shape[-2:]
    levels = [(F.interpolate(DIV_FLOW * outs[0], size=(H, W), mode="bilinear", align_corners=False), x0, x1)]
    for o in outs:                                   # network's own scales; flow converted to that scale's pixels
        h, w = o.shape[-2:]
        f = DIV_FLOW * o
        f = torch.stack([f[:, 0] * w / W, f[:, 1] * h / H], 1)
        levels.append((f, F.interpolate(x0, size=(h, w), mode="area"), F.interpolate(x1, size=(h, w), mode="area")))
    total, photo0 = 0.0, None
    for (f, a, b), wt in zip(levels, LEVEL_W):
        photo = charb(a - warp_t(b, f)).mean()
        total = total + wt * (photo + alpha * smoothness(f, a))
        photo0 = photo if photo0 is None else photo0
    return total, photo0


@torch.no_grad()
def validate(net, loader, dev):
    net.eval()
    res, base = [], []
    for x0, x1 in loader:
        x0, x1 = x0.to(dev), x1.to(dev)
        out = net(make_input(x0, x1))
        out = out[0] if isinstance(out, (tuple, list)) else out
        f = DIV_FLOW * F.interpolate(out, size=x0.shape[-2:], mode="bilinear", align_corners=False)
        res.append(((x0 - warp_t(x1, f)) ** 2).mean().item())
        base.append(((x0 - x1) ** 2).mean().item())
    return float(np.mean(res)), float(np.mean(base))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acdc_dir", required=True)
    ap.add_argument("--flownet_repo", required=True)
    ap.add_argument("--init_ckpt", required=True)
    ap.add_argument("--out", default="flownets_cardiac.pth")
    ap.add_argument("--log", default="results/finetune_log.csv")
    ap.add_argument("--n_test", type=int, default=10)
    ap.add_argument("--n_train", type=int, default=35)
    ap.add_argument("--n_val", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--iters_per_epoch", type=int, default=500)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--crop", type=int, default=192, help="must be a multiple of 64")
    ap.add_argument("--max_stride", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=1.0, help="smoothness weight")
    ap.add_argument("--noise_aug", type=int, default=1, help="1 = noisy network input, clean loss")
    a = ap.parse_args()
    assert a.crop % 64 == 0
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)

    pats = sorted(p for p in Path(a.acdc_dir).glob("patient*") if p.is_dir())
    print("held-out test patients (never loaded):", [p.name for p in pats[:a.n_test]])
    rest = pats[a.n_test:]
    tr, va = rest[:a.n_train], rest[a.n_train:a.n_train + a.n_val]
    assert tr and va, f"need patients beyond the first {a.n_test}; found {len(rest)}"

    sys.path.insert(0, a.flownet_repo)
    import models
    data = torch.load(a.init_ckpt, map_location="cpu", weights_only=False)
    net = models.__dict__[data["arch"]](data).to(dev)

    dtr = ACDCPairs(tr, a.crop, a.max_stride, train=True)
    dva = ACDCPairs(va, a.crop, 1, train=False)
    ltr = torch.utils.data.DataLoader(dtr, batch_size=a.bs, shuffle=True, num_workers=0, drop_last=True)
    lva = torch.utils.data.DataLoader(dva, batch_size=a.bs, shuffle=False, num_workers=0)

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * a.iters_per_epoch)
    v0, base = validate(net, lva, dev)
    print(f"before training: val MSE pretrained={v0:.3e}   no-motion baseline={base:.3e}")
    log, best = [dict(epoch=0, train_loss=np.nan, train_photo=np.nan, val_mse=v0, val_baseline=base)], v0
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, a.epochs + 1):
        net.train()
        tl, tp, n, t0 = 0.0, 0.0, 0, time.perf_counter()
        for it, (x0, x1) in enumerate(ltr):
            if it >= a.iters_per_epoch:
                break
            x0, x1 = x0.to(dev), x1.to(dev)
            if a.noise_aug:                                   # noisy input to the net, loss on the clean frames
                s = noise_sigma(x0.shape[0], dev)
                inp = make_input(rician(x0, s), rician(x1, s))
            else:
                inp = make_input(x0, x1)
            loss, photo = multiscale_loss(net(inp), x0, x1, a.alpha)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
            tl += loss.item(); tp += photo.item(); n += 1
            if it % 50 == 0:
                print(f"ep {ep} it {it:4d}  loss {loss.item():.4f}  photo {photo.item():.4f}  "
                      f"{(time.perf_counter() - t0) / (it + 1):.2f}s/it")
        v, base = validate(net, lva, dev)
        log.append(dict(epoch=ep, train_loss=tl / max(n, 1), train_photo=tp / max(n, 1), val_mse=v, val_baseline=base))
        pd.DataFrame(log).to_csv(a.log, index=False)
        print(f"== epoch {ep}: train loss {tl / max(n, 1):.4f}  val MSE {v:.3e}  (baseline {base:.3e})")
        ck = {"arch": data["arch"], "state_dict": net.state_dict(), "epoch": ep, "val_mse": v}
        torch.save(ck, a.out.replace(".pth", "_last.pth"))
        if v < best:
            best = v
            torch.save(ck, a.out)
            print("   saved best ->", a.out)
    if not Path(a.out).exists():
        print("WARNING: validation never improved on the pretrained model; the *_last.pth file holds the final weights.")


if __name__ == "__main__":
    main()
