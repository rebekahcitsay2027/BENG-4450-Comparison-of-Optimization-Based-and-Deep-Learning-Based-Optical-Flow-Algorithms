"""
SUPERVISED fine-tuning of FlowNetS on synthetic deformations of real ACDC frames (v4).

Each training sample: a real (augmented) ACDC frame I0, a random known deformation
(synth_flow.make_pair) giving I1 and exact ground-truth flow u, independent Rician noise on
both frames.  Loss: FlowNet-style multi-scale end-point error (EPE) against u.

Same patient split as finetune_flownets.py (first --n_test held out and never loaded).
Needs synth_flow.py and finetune_flownets.py in the same folder.

Smoke test:
  python finetune_supervised.py --acdc_dir ACDC\\training --flownet_repo FlowNetPytorch ^
      --init_ckpt FlowNetPytorch\\weights\\flownets_EPE1.951.pth --n_train 2 --n_val 1 --epochs 1 --iters_per_epoch 5
Real run: same without the last three arguments (add --init_ckpt flownets_cardiac_v2.pth to start from v2 instead).
"""
import argparse, math, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import synth_flow as sf
from finetune_flownets import ACDCPairs, DIV_FLOW, LEVEL_W, make_input, validate


class SynthPairs(ACDCPairs):
    """Real augmented frame -> (I0, I1, u) with exact ground truth u."""

    def __init__(self, pdirs, crop, train, noise_max=0.05, seed=None):
        super().__init__(pdirs, crop, max_stride=2 if train else 1, train=train)
        self.noise_max, self.seed = noise_max, seed          # seed != None -> deterministic (validation)

    def __getitem__(self, i):
        a, _ = super().__getitem__(i)                        # augmented real frame (1, c, c)
        rng = np.random.default_rng(self.seed + i if self.seed is not None else random.getrandbits(32))
        I0 = a[0].numpy().astype(np.float32)
        d = float(np.exp(rng.uniform(np.log(0.05), np.log(4.0))))      # log-uniform: 0.05 .. 4 px
        I1, u = sf.make_pair(I0, rng, d, "smooth")
        if self.seed is not None:
            s = 0.02
        else:
            s = float(rng.uniform(0, self.noise_max)) if rng.random() < 0.7 else 0.0
        x0, x1 = sf.add_rician(I0, s, rng), sf.add_rician(I1, s, rng)     # independent noise per frame
        return torch.from_numpy(x0)[None], torch.from_numpy(x1)[None], torch.from_numpy(u)


def epe_loss(outs, u):
    """FlowNet multi-scale EPE in pixel units. u: (B,2,H,W) ground truth in full-res pixels."""
    outs = list(outs) if isinstance(outs, (tuple, list)) else [outs]
    H, W = u.shape[-2:]
    levels = [(F.interpolate(DIV_FLOW * outs[0], size=(H, W), mode="bilinear", align_corners=False), u)]
    for o in outs:                                            # network's own scales; targets averaged down
        h, w = o.shape[-2:]
        levels.append((DIV_FLOW * o, F.interpolate(u, size=(h, w), mode="area")))
    total, epe0 = 0.0, None
    for (f, t), wt in zip(levels, LEVEL_W):
        epe = torch.sqrt(((f - t) ** 2).sum(1) + 1e-6).mean()
        total = total + wt * epe
        epe0 = epe if epe0 is None else epe0
    return total, epe0


@torch.no_grad()
def val_epe(net, loader, dev):
    net.eval()
    res, zero = [], []
    for x0, x1, u in loader:
        x0, x1, u = x0.to(dev), x1.to(dev), u.to(dev)
        out = net(make_input(x0, x1))
        out = out[0] if isinstance(out, (tuple, list)) else out
        f = DIV_FLOW * F.interpolate(out, size=u.shape[-2:], mode="bilinear", align_corners=False)
        res.append(torch.sqrt(((f - u) ** 2).sum(1)).mean().item())
        zero.append(torch.sqrt((u ** 2).sum(1)).mean().item())
    return float(np.mean(res)), float(np.mean(zero))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acdc_dir", required=True)
    ap.add_argument("--flownet_repo", required=True)
    ap.add_argument("--init_ckpt", required=True)
    ap.add_argument("--out", default="flownets_cardiac_sup.pth")
    ap.add_argument("--log", default="results/finetune_log_sup.csv")
    ap.add_argument("--n_test", type=int, default=10)
    ap.add_argument("--n_train", type=int, default=35)
    ap.add_argument("--n_val", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--iters_per_epoch", type=int, default=500)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--crop", type=int, default=192, help="multiple of 64")
    ap.add_argument("--noise_max", type=float, default=0.05)
    ap.add_argument("--select", choices=["synth", "real"], default="synth",
                    help="checkpoint selection: lowest synthetic val EPE, or lowest real-frame val MSE")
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

    dtr = SynthPairs(tr, a.crop, train=True, noise_max=a.noise_max)
    dva_s = SynthPairs(va, a.crop, train=False, seed=12345)          # fixed synthetic validation pairs
    dva_r = ACDCPairs(va, a.crop, 1, train=False)                    # real validation pairs (transfer monitor)
    ltr = torch.utils.data.DataLoader(dtr, batch_size=a.bs, shuffle=True, num_workers=0, drop_last=True)
    lva_s = torch.utils.data.DataLoader(dva_s, batch_size=a.bs, shuffle=False, num_workers=0)
    lva_r = torch.utils.data.DataLoader(dva_r, batch_size=a.bs, shuffle=False, num_workers=0)

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    total = a.epochs * a.iters_per_epoch
    warm = max(1, min(100, total // 10))                 # short linear warm-up, then cosine decay
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: min(1.0, (st + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(st, total) / total)))
    e0, zero = val_epe(net, lva_s, dev)
    m0, mbase = validate(net, lva_r, dev)
    print(f"before training: synthetic val EPE={e0:.3f}px (zero-flow EPE={zero:.3f}px)   "
          f"real val MSE={m0:.3e} (no-motion {mbase:.3e})")
    log = [dict(epoch=0, train_loss=np.nan, train_epe=np.nan, val_epe=e0, val_epe_zero=zero,
                val_mse_real=m0, val_mse_real_baseline=mbase)]
    best = e0 if a.select == "synth" else m0
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, a.epochs + 1):
        net.train()
        tl, te, n, t0 = 0.0, 0.0, 0, time.perf_counter()
        for it, (x0, x1, u) in enumerate(ltr):
            if it >= a.iters_per_epoch:
                break
            x0, x1, u = x0.to(dev), x1.to(dev), u.to(dev)
            loss, epe = epe_loss(net(make_input(x0, x1)), u)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
            tl += loss.item(); te += epe.item(); n += 1
            if it % 50 == 0:
                print(f"ep {ep} it {it:4d}  loss {loss.item():.4f}  EPE {epe.item():.3f}px  "
                      f"{(time.perf_counter() - t0) / (it + 1):.2f}s/it")
        e, zero = val_epe(net, lva_s, dev)
        m, mbase = validate(net, lva_r, dev)
        log.append(dict(epoch=ep, train_loss=tl / max(n, 1), train_epe=te / max(n, 1), val_epe=e,
                        val_epe_zero=zero, val_mse_real=m, val_mse_real_baseline=mbase))
        pd.DataFrame(log).to_csv(a.log, index=False)
        print(f"== epoch {ep}: train EPE {te / max(n, 1):.3f}px | synthetic val EPE {e:.3f}px (zero-flow {zero:.3f}) | "
              f"real val MSE {m:.3e} (no-motion {mbase:.3e})")
        ck = {"arch": data["arch"], "state_dict": net.state_dict(), "epoch": ep, "val_epe": e, "val_mse_real": m}
        torch.save(ck, a.out.replace(".pth", "_last.pth"))
        score = e if a.select == "synth" else m
        if score < best:
            best = score
            torch.save(ck, a.out)
            print("   saved best ->", a.out)
    if not Path(a.out).exists():
        print("WARNING: validation never improved on the starting model; the *_last.pth file holds the final weights.")


if __name__ == "__main__":
    main()
