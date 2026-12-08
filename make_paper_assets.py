"""
make_paper_assets.py  --  everything for the paper in one run.

Put next to flow_compare.py and make_figures.py (all three must be the latest versions).

  python make_paper_assets.py --acdc_dir ACDC\\training --flownet_repo FlowNetPytorch ^
     --flownet_ckpt FlowNetPytorch\\weights\\flownets_EPE1.951.pth ^
     --flownet_ft_ckpt flownets_cardiac_v3.pth --flownet_sup_ckpt flownets_cardiac_sup.pth ^
     --v1_dir results_v1 --v2_dir results_v2

Outputs (folder paper_assets\\ by default)
  tables\\    every table as .csv (opens in Excel) and .md
  figures\\   all CSV-based figures (noise, main metrics, paired, Dice, ablation, synthetic EPE, training curves)
  figures\\patients\\<mode>\\   per-patient detail figures: flow colour map | flow arrows | difference image, all methods
  figures\\flow_overview_<mode>_patients_XX-YY.png   all patients x all methods on one page
  figures\\gifs\\   (with --gif) animated flow over the whole cardiac cycle, one per patient
modes:  maxmotion = consecutive frame pair with the largest TV-L1 motion (per patient)
        edes      = end-diastole -> end-systole directly (large motion)

Flags:  --skip_tables  --skip_csv_figs  --skip_flows  --gif  --n_patients 10  --modes maxmotion edes
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import flow_compare as fc
import make_figures as mf
from make_figures import COL, flow_to_rgb, color_wheel

ORDER = ["none", "tvl1", "flownets", "flownets_ft", "flownets_sup"]
NAME = {"none": "No motion compensation", "tvl1": "TV-L1", "flownets": "FlowNetS pretrained",
        "flownets_ft": "FlowNetS fine-tuned (self-supervised)", "flownets_sup": "FlowNetS fine-tuned (supervised, synthetic)"}
SHORT = {"none": "No motion", "tvl1": "TV-L1", "flownets": "FlowNetS\npretrained",
         "flownets_ft": "FlowNetS\nself-supervised", "flownets_sup": "FlowNetS\nsupervised"}
CONFIGS = {   # training settings used in this project (from the command lines that were run)
    "v1": dict(Training="self-supervised", Init="pretrained", Loss="photometric + smoothness", Alpha="1.0", LR="2e-5",
               Input_noise="yes", Frame_stride="1-2", Epochs="5"),
    "v2": dict(Training="self-supervised", Init="pretrained", Loss="photometric + smoothness", Alpha="0.1", LR="1e-4",
               Input_noise="no", Frame_stride="1-4", Epochs="3"),
    "v3": dict(Training="self-supervised", Init="v2 weights", Loss="photometric + smoothness", Alpha="0.1", LR="5e-5",
               Input_noise="no", Frame_stride="1-4", Epochs="5"),
    "v4": dict(Training="supervised (synthetic GT)", Init="pretrained", Loss="multi-scale EPE", Alpha="-", LR="1e-4 + warm-up",
               Input_noise="yes (<=0.05)", Frame_stride="n/a", Epochs="3"),
}


# ================================================================== tables
def pfmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def holm(ps):
    """Holm step-down adjusted p-values (controls family-wise error across all tests in a table)."""
    ps = np.asarray(ps, float); order = np.argsort(ps); m = len(ps)
    adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(run, 1.0)
    return adj


def pmstd(x, scale=1.0, nd=3):
    return f"{x.mean() * scale:.{nd}f} ± {x.std() * scale:.{nd}f}"


def pm(df, metric):
    """Per-patient mean of a metric -> DataFrame[patient x method]."""
    return df.groupby(["patient", "method"])[metric].mean().unstack()


def save(df, name, tdir, index=False):
    df.to_csv(tdir / f"{name}.csv", index=index, encoding="utf-8-sig")
    esc = lambda v: str(v).replace("|", "\\|")
    cols = ([df.index.name or ""] if index else []) + [esc(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, r in df.iterrows():
        vals = ([esc(idx)] if index else []) + [esc(v) for v in r.tolist()]
        lines.append("| " + " | ".join(vals) + " |")
    (tdir / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")
    print("  saved table:", name)


def table_main(df, tdir):
    ms = [m for m in ORDER if m in set(df.method)]
    P = {k: pm(df, k) for k in ("mse", "ssim", "flow_tv", "mean_mag", "time_s")}
    rows = []
    for m in ms:
        r = {"Method": NAME[m], "MSE (x1e-4)": pmstd(P["mse"][m], 1e4, 2)}
        base = P["mse"]["none"]
        r["MSE vs no-motion"] = "-" if m == "none" else f"{(P['mse'][m].mean() / base.mean() - 1) * 100:+.0f}%"
        r["p vs no-motion"] = "-" if m == "none" else pfmt(stats.ttest_rel(P["mse"][m], base).pvalue)
        r["p vs TV-L1"] = "-" if m in ("none", "tvl1") or "tvl1" not in ms else pfmt(stats.ttest_rel(P["mse"][m], P["mse"]["tvl1"]).pvalue)
        r["SSIM"] = pmstd(P["ssim"][m], 1, 3)
        r["Flow roughness"] = pmstd(P["flow_tv"][m], 1, 4)
        r["Mean |flow| (px)"] = pmstd(P["mean_mag"][m], 1, 3)
        r["Time per pair (s)"] = "~0" if m == "none" else pmstd(P["time_s"][m], 1, 3)
        rows.append(r)
    save(pd.DataFrame(rows), "table1_main_metrics", tdir)
    mse = (P["mse"][ms] * 1e4).round(3); mse.columns = [NAME[c] for c in mse.columns]; mse.index.name = "Patient"
    save(mse.reset_index(), "per_patient_mse_x1e-4", tdir)


def table_dice(d, tdir):
    ms = [m for m in ORDER if m in set(d.method)]
    P = d.pivot_table(index=["patient", "label"], columns="method", values="dice")
    rows = [{"Method": NAME[m], **{lab: pmstd(P.xs(lab, level="label")[m], 1, 3) for lab in ("LV", "MYO", "RV")}} for m in ms]
    save(pd.DataFrame(rows), "table2_dice", tdir)
    rows, raw = [], []
    for m in ms:
        for ref in ("none", "tvl1"):
            if m == ref or ref not in ms or (m == "none" and ref == "tvl1"):   # skip self and the duplicate none-vs-tvl1 test
                continue
            for lab in ("LV", "MYO", "RV"):
                x = P.xs(lab, level="label")
                p = stats.ttest_rel(x[m], x[ref]).pvalue
                raw.append(p)
                rows.append({"Method": NAME[m], "Reference": NAME[ref], "Label": lab,
                             "Mean Dice difference": f"{(x[m] - x[ref]).mean():+.3f}", "p (uncorrected)": pfmt(p)})
    for r, q in zip(rows, holm(raw)):
        r["p (Holm-adjusted)"] = pfmt(q)
        r["Significant after Holm (0.05)"] = "yes" if q < 0.05 else "no"
    save(pd.DataFrame(rows), "table2b_dice_paired_tests", tdir)
    for lab in ("LV", "MYO", "RV"):
        t = P.xs(lab, level="label")[ms].round(3); t.columns = [NAME[c] for c in t.columns]
        save(t.reset_index().rename(columns={"patient": "Patient"}), f"per_patient_dice_{lab}", tdir)


def table_noise(df, tdir):
    ms = [m for m in ORDER if m in set(df.method)]
    for metric, scale, nd, name in (("mse", 1e4, 2, "table3_noise_mse_x1e-4"), ("ssim", 1, 4, "table3b_noise_ssim"),
                                    ("flow_tv", 1, 4, "table3c_noise_flow_roughness")):
        t = (df.pivot_table(index="sigma", columns="method", values=metric, aggfunc="mean")[ms] * scale).round(nd)
        t.columns = [NAME[c] for c in t.columns]; t.index.name = "Noise sigma"
        save(t.reset_index(), name, tdir)


def table_synth(df, tdir):
    ms = [m for m in ORDER if m in set(df.method)]
    ren = {**NAME, "none": "Zero flow (= motion size)"}
    for st in df["style"].unique():
        t = df[df["style"] == st].pivot_table(index="mag", columns="method", values="epe")[ms].round(3)
        t.columns = [ren[c] for c in t.columns]; t.index.name = "Magnitude parameter (px)"
        save(t.reset_index(), f"table4_synth_epe_{st}", tdir)
    o = df.groupby(["style", "method"]).epe.mean().unstack()[ms].round(3)
    o.columns = [ren[c] for c in o.columns]
    save(o.reset_index(), "table4_synth_epe_overall", tdir)


def table_ablate(df, tdir):
    t = df.groupby(["lam", "warps", "nscales"])[["mse", "ssim", "flow_tv", "time_s"]].mean().reset_index()
    t["mse"] = (t["mse"] * 1e4).round(3); t = t.rename(columns={"mse": "MSE (x1e-4)", "lam": "lambda"})
    save(t.round(4), "table5_tvl1_ablation_single_patient", tdir)


def find_csv(d, name):
    if not d:
        return None
    for base in (Path(d), Path(d) / "results"):          # handles accidentally nested backups
        if (base / name).exists():
            return base / name
    return None


def first_existing(paths):
    return next((p for p in paths if Path(p).exists()), None)


def logs_for(a):
    r, v1, v2 = Path(a.results), Path(a.v1_dir), Path(a.v2_dir)
    return {"v1": first_existing([r / "finetune_log_v1.csv", v1 / "finetune_log_v1.csv", v1 / "results" / "finetune_log_v1.csv", v1 / "finetune_log.csv"]),
            "v2": first_existing([r / "finetune_log_v2.csv", v2 / "finetune_log_v2.csv", v2 / "results" / "finetune_log_v2.csv"]),
            "v3": first_existing([r / "finetune_log_v3.csv"]),
            "v4": first_existing([r / "finetune_log_sup.csv"])}


def test_numbers(main_p, dice_p, method):
    out = {"Test MSE (x1e-4)": "n/a", "Test SSIM": "n/a", "Dice LV": "n/a", "Dice MYO": "n/a", "Dice RV": "n/a", "Mean |flow| (px)": "n/a"}
    if main_p is None or dice_p is None:
        return out
    m, d = pd.read_csv(main_p), pd.read_csv(dice_p)
    if method not in set(m.method):
        return out
    out["Test MSE (x1e-4)"] = f"{pm(m, 'mse')[method].mean() * 1e4:.2f}"
    out["Test SSIM"] = f"{pm(m, 'ssim')[method].mean():.4f}"
    out["Mean |flow| (px)"] = f"{pm(m, 'mean_mag')[method].mean():.3f}"
    g = d[d.method == method].groupby("label").dice.mean()
    for lab in ("LV", "MYO", "RV"):
        out[f"Dice {lab}"] = f"{g[lab]:.3f}" if lab in g else "n/a"
    return out


def table_finetune_summary(a, tdir):
    res, logs = Path(a.results), logs_for(a)
    src = {"v1": (a.v1_dir, "flownets_ft"), "v2": (a.v2_dir, "flownets_ft"), "v3": (res, "flownets_ft"), "v4": (res, "flownets_sup")}
    rows = []
    for v, cfg in CONFIGS.items():
        d, method = src[v]
        r = {"Run": v, **cfg}
        lg = logs[v]
        val = "n/a"
        if lg:
            L = pd.read_csv(lg)
            col = "val_mse_real" if "val_mse_real" in L else "val_mse"
            val = f"{L[col].iloc[int(L['val_epe'].idxmin()) if 'val_epe' in L else int(L[col].idxmin())] * 1e4:.2f}"
        r["Val MSE (x1e-4)"] = val
        r.update(test_numbers(find_csv(d, "main.csv"), find_csv(d, "dice.csv"), method))
        rows.append(r)
    ref = []
    for method in ("flownets", "tvl1", "none"):
        r = {"Run": NAME[method]}
        r.update(test_numbers(find_csv(res, "main.csv"), find_csv(res, "dice.csv"), method))
        ref.append(r)
    save(pd.concat([pd.DataFrame(rows), pd.DataFrame(ref)], ignore_index=True).fillna("-"), "table6_finetuning_configurations", tdir)


def build_tables(a, tdir):
    tdir.mkdir(parents=True, exist_ok=True)
    res = Path(a.results)
    for name, fn in (("main.csv", table_main), ("dice.csv", table_dice), ("noise.csv", table_noise),
                     ("synth.csv", table_synth), ("ablate.csv", table_ablate)):
        if (res / name).exists():
            fn(pd.read_csv(res / name), tdir)
        else:
            print("  skipping", name, "(not found in", res, ")")
    table_finetune_summary(a, tdir)
    pd.DataFrame([{"Run": k, **v} for k, v in CONFIGS.items()]).to_csv(tdir / "training_configs.csv", index=False)


# ================================================================== CSV-based figures
def fig_all_runs(a, out):
    logs = {k: pd.read_csv(p) for k, p in logs_for(a).items() if p}
    if not logs:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
    base = None
    for (k, L), c in zip(logs.items(), ("tab:purple", "tab:green", "tab:olive", "tab:red")):
        col = "val_mse_real" if "val_mse_real" in L else "val_mse"
        ax.plot(L["epoch"], L[col], marker="o", color=c, label={"v1": "v1 self-sup. (alpha=1)", "v2": "v2 self-sup. (alpha=0.1)",
                                                               "v3": "v3 (v2 continued)", "v4": "v4 supervised (synthetic)"}[k])
        base = L["val_baseline" if "val_baseline" in L else "val_mse_real_baseline"].iloc[-1]
    if base:
        ax.axhline(base, color="0.5", ls="--", label="No motion comp.")
    ax.set_xlabel("epoch (0 = starting weights)"); ax.set_ylabel("MSE on real validation frames")
    ax.set_title("All fine-tuning runs (validation patients)", fontsize=10); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.savefig(out / "fig10_all_finetuning_runs.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def csv_figs(a, fdir):
    fdir.mkdir(parents=True, exist_ok=True)
    res = Path(a.results)
    jobs = [("noise.csv", mf.fig_noise), ("main.csv", mf.fig_main), ("main.csv", mf.fig_paired), ("dice.csv", mf.fig_dice),
            ("ablate.csv", mf.fig_ablate), ("synth.csv", mf.fig_synth), ("finetune_log_sup.csv", mf.fig_sup_training)]
    lg3 = res / "finetune_log_v3.csv"
    jobs.append((lg3.name if lg3.exists() else "finetune_log.csv", mf.fig_training))
    for csv, fn in jobs:
        if (res / csv).exists():
            fn(pd.read_csv(res / csv), fdir)
            print("  figure from", csv, "->", fn.__name__)
        else:
            print("  skipping", fn.__name__, "(", csv, "not found )")
    fig_all_runs(a, fdir)


# ================================================================== per-patient flow figures
def heart_crop(mask, shape, size=128):
    h, w = shape
    sh, sw = min(size, h), min(size, w)
    ys, xs = np.nonzero(mask)
    cy, cx = (ys.mean(), xs.mean()) if len(ys) else (h / 2, w / 2)
    y0 = int(np.clip(round(cy - sh / 2), 0, h - sh)); x0 = int(np.clip(round(cx - sw / 2), 0, w - sw))
    return slice(y0, y0 + sh), slice(x0, x0 + sw)


def collect(a, methods):
    pats = sorted(p for p in Path(a.acdc_dir).glob("patient*") if p.is_dir())[:a.n_patients]
    data, gifs = {m: {} for m in a.modes}, {}
    for p in pats:
        print("  patient", p.name)
        frames, ed, es, m_ed, _ = fc.load_patient(p)
        T, sl = len(frames), heart_crop(m_ed, frames[0].shape)
        tv_all = [fc.tvl1(frames[t], frames[t + 1]) for t in range(T - 1)] if ("maxmotion" in a.modes or a.gif) else None
        for mode in a.modes:
            if mode == "maxmotion":
                t0 = int(np.argmax([np.linalg.norm(f[sl], axis=-1).mean() for f in tv_all])); t1 = t0 + 1
            else:
                t0, t1 = ed - 1, es - 1
            I0, I1 = frames[t0], frames[t1]
            flows = {n: (tv_all[t0] if (n == "tvl1" and mode == "maxmotion") else fn(I0, I1)) for n, fn in methods.items()}
            data[mode][p.name] = dict(I0=I0, I1=I1, flows=flows, sl=sl, t0=t0, t1=t1)
        if a.gif:
            fl = {n: [(tv_all[t] if n == "tvl1" else fn(frames[t], frames[t + 1]))[sl].astype(np.float16) for t in range(T - 1)]
                  for n, fn in methods.items() if n != "none"}
            gifs[p.name] = dict(frames=[f[sl] for f in frames], flows=fl)
    return data, gifs


def global_vmax(dm):
    mags = np.concatenate([np.linalg.norm(d["flows"]["tvl1"][d["sl"]], axis=-1).ravel() for d in dm.values()])
    return max(float(np.percentile(mags, 99)), 0.05)


def fig_overview(dm, names, vmax, mode, fdir):
    pats = list(dm)
    for g in range(0, len(pats), 5):
        grp = pats[g:g + 5]
        ncol = 1 + len(names)
        fig, ax = plt.subplots(len(grp), ncol, figsize=(2.3 * ncol + 0.9, 2.3 * len(grp) + 0.7), squeeze=False)
        fig.subplots_adjust(left=0.08, right=0.89, top=0.93, bottom=0.01, wspace=0.03, hspace=0.04)
        for i, p in enumerate(grp):
            d = dm[p]
            ax[i, 0].imshow(d["I0"][d["sl"]], cmap="gray", vmin=0, vmax=1)
            ax[i, 0].text(-0.06, 0.5, p, transform=ax[i, 0].transAxes, ha="right", va="center", fontsize=8)
            for j, n in enumerate(names, 1):
                ax[i, j].imshow(flow_to_rgb(d["flows"][n][d["sl"]], vmax))
            if i == 0:
                ax[0, 0].set_title("frame t", fontsize=8)
                for j, n in enumerate(names, 1):
                    ax[0, j].set_title(SHORT[n], fontsize=8)
        for x in ax.ravel():
            x.axis("off")
        color_wheel(fig.add_axes([0.915, 0.45, 0.075, 0.1]))
        what = "consecutive pair with largest motion" if mode == "maxmotion" else "ED to ES"
        fig.suptitle(f"Estimated flow, {what} (brightness saturates at {vmax:.2f} px, same scale everywhere)", fontsize=9)
        f = fdir / f"flow_overview_{mode}_patients_{g + 1:02d}-{g + len(grp):02d}.png"
        fig.savefig(f, dpi=170); plt.close(fig)


def fig_detail(name, d, vmax, mode, out, step=8):
    names = list(d["flows"])
    I0, I1, sl = d["I0"], d["I1"], d["sl"]
    warped = {n: fc.warp(I1, f) for n, f in d["flows"].items()}
    dmax = np.percentile(np.concatenate([np.abs(I0 - w)[sl].ravel() for w in warped.values()]), 99.5)
    gain = 6.0 / vmax
    fig, ax = plt.subplots(len(names), 3, figsize=(9.5, 3.1 * len(names)), squeeze=False, constrained_layout=True)
    rows = []
    for i, n in enumerate(names):
        f = d["flows"][n][sl]
        mag = float(np.linalg.norm(f, axis=-1).mean())
        mse = float(np.mean((I0 - warped[n]) ** 2))
        rows.append((n, mag, mse))
        ax[i, 0].imshow(flow_to_rgb(f, vmax)); ax[i, 0].set_title(f"{SHORT[n].replace(chr(10), ' ')}\nmean |flow| = {mag:.3f} px", fontsize=8)
        ax[i, 1].imshow(I0[sl], cmap="gray", vmin=0, vmax=1)
        ys, xs = np.mgrid[step // 2:f.shape[0]:step, step // 2:f.shape[1]:step]
        ax[i, 1].quiver(xs, ys, f[ys, xs, 0] * gain, f[ys, xs, 1] * gain, angles="xy", scale_units="xy", scale=1,
                        color="yellow", width=0.006, headwidth=3)
        ax[i, 1].set_title(f"flow arrows (x{gain:.0f})", fontsize=8)
        ax[i, 2].imshow(np.abs(I0 - warped[n])[sl], cmap="magma", vmin=0, vmax=dmax)
        ax[i, 2].set_title(f"|frame t - warped t+1|\nMSE = {mse:.2e}", fontsize=8)
    for x in ax.ravel():
        x.axis("off")
    fig.suptitle(f"{name}: frames {d['t0'] + 1} -> {d['t1'] + 1} ({mode}); colour scale {vmax:.2f} px", fontsize=10)
    fig.savefig(out / f"{name}_detail.png", dpi=150); plt.close(fig)
    return rows


def make_gif(name, g, vmax, path):
    from matplotlib.animation import FuncAnimation, PillowWriter
    names = list(g["flows"])
    fig, ax = plt.subplots(1, 1 + len(names), figsize=(2.6 * (1 + len(names)), 3.0))
    im0 = ax[0].imshow(g["frames"][0], cmap="gray", vmin=0, vmax=1); ax[0].set_title("cine frame", fontsize=8)
    ims = []
    for k, n in enumerate(names, 1):
        ims.append(ax[k].imshow(flow_to_rgb(g["flows"][n][0].astype(np.float32), vmax))); ax[k].set_title(SHORT[n].replace("\n", " "), fontsize=8)
    for x in ax:
        x.axis("off")
    ttl = fig.suptitle("", fontsize=9)

    def upd(t):
        im0.set_data(g["frames"][t])
        for im, n in zip(ims, names):
            im.set_data(flow_to_rgb(g["flows"][n][t].astype(np.float32), vmax))
        ttl.set_text(f"{name}: frame {t + 1} -> {t + 2}  (colour scale {vmax:.2f} px)")
        return [im0, *ims]
    FuncAnimation(fig, upd, frames=len(g["flows"][names[0]]), blit=False).save(str(path), writer=PillowWriter(fps=4), dpi=80)
    plt.close(fig)


def flow_figs(a, fdir):
    fdir.mkdir(parents=True, exist_ok=True)
    methods = {"none": lambda x, y: np.zeros(x.shape + (2,), np.float32), "tvl1": fc.tvl1}
    if a.flownet_repo and a.flownet_ckpt:
        methods["flownets"] = fc.FlowNetS(a.flownet_repo, a.flownet_ckpt)
    if a.flownet_repo and a.flownet_ft_ckpt:
        methods["flownets_ft"] = fc.FlowNetS(a.flownet_repo, a.flownet_ft_ckpt)
    if a.flownet_repo and a.flownet_sup_ckpt:
        methods["flownets_sup"] = fc.FlowNetS(a.flownet_repo, a.flownet_sup_ckpt)
    print("computing flows for", a.n_patients, "patients; methods:", list(methods))
    data, gifs = collect(a, methods)
    names = [n for n in methods if n != "none"]
    table_rows, vmax_first = [], None
    for mode in a.modes:
        vmax = global_vmax(data[mode]); vmax_first = vmax_first or vmax
        fig_overview(data[mode], names, vmax, mode, fdir)
        pdir = fdir / "patients" / mode; pdir.mkdir(parents=True, exist_ok=True)
        for p, d in data[mode].items():
            for n, mag, mse in fig_detail(p, d, vmax, mode, pdir):
                table_rows.append(dict(Patient=p, Mode=mode, Frames=f"{d['t0'] + 1}->{d['t1'] + 1}", Method=NAME[n],
                                       **{"Mean |flow| in crop (px)": round(mag, 4), "MSE (x1e-4), full image": round(mse * 1e4, 3)}))
        print("  figures done for mode:", mode, f"(colour scale {vmax:.2f} px)")
    tdir = Path(a.out) / "tables"; tdir.mkdir(parents=True, exist_ok=True)
    save(pd.DataFrame(table_rows), "table7_visualised_frame_pairs", tdir)
    if a.gif:
        gdir = fdir / "gifs"; gdir.mkdir(parents=True, exist_ok=True)
        for p, g in gifs.items():
            make_gif(p, g, vmax_first, gdir / f"{p}_cycle.gif")
        print("  gifs done")


# ================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acdc_dir", required=True)
    ap.add_argument("--flownet_repo"); ap.add_argument("--flownet_ckpt")
    ap.add_argument("--flownet_ft_ckpt"); ap.add_argument("--flownet_sup_ckpt")
    ap.add_argument("--results", default="results")
    ap.add_argument("--v1_dir", default="results_v1", help="backup of results from the v1 evaluation")
    ap.add_argument("--v2_dir", default="results_v2", help="backup of results from the v2 evaluation")
    ap.add_argument("--out", default="paper_assets")
    ap.add_argument("--n_patients", type=int, default=10)
    ap.add_argument("--modes", nargs="+", default=["maxmotion", "edes"], choices=["maxmotion", "edes"])
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--skip_tables", action="store_true"); ap.add_argument("--skip_csv_figs", action="store_true")
    ap.add_argument("--skip_flows", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    if not a.skip_tables:
        print("[tables]"); build_tables(a, out / "tables")
    if not a.skip_csv_figs:
        print("[figures from CSVs]"); csv_figs(a, out / "figures")
    if not a.skip_flows:
        print("[per-patient flow figures]"); flow_figs(a, out / "figures")
    print("\nDone. Everything is in", out.resolve())


if __name__ == "__main__":
    main()
