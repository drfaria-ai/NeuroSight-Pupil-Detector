#!/usr/bin/env python3
"""
Revision analyses for the NeuroSight benchmark (uses the frozen splits, caches and runs of ns_bench.py).

  ellipse          evaluate the ellipse head (semi-axes, diameter, orientation) on OpenEDS2020 test frames
                   against the ellipse fitted to the human mask at original resolution; compares with the
                   ellipse fitted to the predicted mask. Writes runs/*/test_ellipse.csv and tables/tab_ellipse.tex
  classic_summary  learning-free detectors (classical, PuRe, ElSe, ExCuSe) without the 10^4 px failure
                   penalty: detection rate, error on detected frames, PDR over all frames -> tables/tab_classical.tex

Usage:  python ns_extra.py ellipse --data_root ... --work ...
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ns_bench as nb  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

NAMES = dict(frame="Single frame", mean="Temporal mean", gate="Temporal gate (reference)", gate_cons="Gate + consistency",
             gate_pseudo="Gate + pseudo-circle LPW", gate_openeds="Gate, OpenEDS only", gate_human="Gate, human labels only",
             gate_gap="Gate, pooled-regression center", ritnet="RITnet (seg. only)", ritnet_mt="RITnet + our heads",
             ritnet_mt_gn="RITnet (GN) + our heads", gate_T3="Gate, T=3", gate_causal="Gate, causal T=5",
             classic="Classical dark-pupil", pure="PuRe", excuse="ExCuSe", gate_lpw="Gate, LPW only")
NAMES["else"] = "ElSe"


def shape_to_orig(a, b, th, sx, sy):
    """Ellipse (semi-axes a,b, orientation th) in a frame scaled by A=diag(sx,sy) -> original frame.
    Q = R diag(a^2,b^2) R^T ; Q' = A Q A^T ; semi-axes = sqrt(eig), orientation of major eigenvector."""
    c, s = math.cos(th), math.sin(th)
    R = np.array([[c, -s], [s, c]])
    Q = R @ np.diag([a * a, b * b]) @ R.T
    A = np.diag([sx, sy])
    Qp = A @ Q @ A.T
    w, V = np.linalg.eigh(Qp)
    w = np.clip(w, 0, None)
    a2, b2 = math.sqrt(w[1]), math.sqrt(w[0])
    th2 = math.atan2(V[1, 1], V[0, 1]) % math.pi
    return a2, b2, th2


def ang_err_deg(t1, t2):
    d = abs((t1 - t2) % math.pi)
    return math.degrees(min(d, math.pi - d))


@torch.no_grad()
def eval_ellipse_run(model, cfg, st, dev, bs, limit=0):
    T = cfg[1]; causal = cfg[5]
    te = st.oe_idx("test")
    te = np.array([i for i in te if st.oe_meta.gvalid.values[i] == 1])
    if limit:
        te = te[:limit]
    S = st.oe_X.shape[-1]
    has_head = not getattr(model, "seg_only", False)
    rows = []
    for k in range(0, len(te), bs):
        ii = te[k:k + bs]
        x, _, _, _ = st.batch_openeds(ii, T, causal)
        lg, g, _ = model(nb.to_t(x, dev), (T - 1) if causal else -1)
        g = g.float().cpu().numpy()
        for j, i in enumerate(ii):
            r = st.oe_meta.iloc[i]
            H0, W0 = int(r.H0), int(r.W0)
            ref = nb.ellipse_from_mask(nb.read_mask(nb.absd(r.human)))
            if ref is None:
                continue
            rcx, rcy, ra, rb, rth = ref
            row = dict(i=int(i), group=r.group, seq=r.seq, ref_a=ra, ref_b=rb, ref_th=rth, ref_d=2 * math.sqrt(ra * rb),
                       ref_ratio=rb / max(ra, 1e-6))
            if has_head:
                a_n, b_n = g[j, 2] * S, g[j, 3] * S
                th_n = 0.5 * math.atan2(g[j, 5], g[j, 4])
                a, b, th = shape_to_orig(max(a_n, b_n), min(a_n, b_n), th_n if a_n >= b_n else th_n + math.pi / 2, W0 / S, H0 / S)
                row.update(head_a=a, head_b=b, head_th=th, head_d=2 * math.sqrt(a * b))
            # ellipse fitted to the predicted pupil mask at original resolution
            l = F.interpolate(lg[j:j + 1].float(), size=(H0, W0), mode="bilinear", align_corners=False)
            pred = l.argmax(1)[0].cpu().numpy().astype(np.uint8)
            e = nb.ellipse_from_mask(pred)
            if e is not None:
                row.update(mask_a=e[2], mask_b=e[3], mask_th=e[4], mask_d=2 * math.sqrt(e[2] * e[3]))
            rows.append(row)
    return pd.DataFrame(rows)


def summarise_ellipse(d, src, ang_ratio=0.85):
    if f"{src}_a" not in d or d[f"{src}_a"].isna().all():
        return {}
    ok = d[f"{src}_a"].notna()
    dd = d[ok]
    ea = (dd[f"{src}_a"] - dd.ref_a).abs(); eb = (dd[f"{src}_b"] - dd.ref_b).abs()
    ed = (dd[f"{src}_d"] - dd.ref_d).abs(); rel = 100 * ed / dd.ref_d
    elong = dd.ref_ratio < ang_ratio
    eth = np.array([ang_err_deg(t1, t2) for t1, t2 in zip(dd[f"{src}_th"][elong], dd.ref_th[elong])])
    return dict(coverage=ok.mean(), a_med=ea.median(), b_med=eb.median(), d_med=ed.median(), d_rel_med=rel.median(),
                d_bias=(dd[f"{src}_d"] - dd.ref_d).median(), th_med=float(np.median(eth)) if len(eth) else np.nan,
                n_angle=int(elong.sum()), n=len(d))


def cmd_ellipse(args):
    w = nb.wpaths(args)
    dev = nb.get_device(args.device)
    stores = {}
    for rd in sorted((w / "runs").glob("fold*/*_s*")):
        if not (rd / "best.pt").exists():
            continue
        v = rd.name.rsplit("_s", 1)[0]
        if v in ("gate_lpw",):
            continue  # never sees OpenEDS: no segmentation or ellipse training
        out = rd / "test_ellipse.csv"
        if out.exists() and not args.overwrite:
            continue
        fk = int(rd.parent.name[4:])
        st = stores.setdefault(fk, nb.Store(w, fk))
        model, ck = nb.load_model(rd / "best.pt", dev)
        nb.log(f"ellipse {rd.parent.name}/{rd.name}")
        eval_ellipse_run(model, ck["cfg"], st, dev, args.eval_bs, args.limit).to_csv(out, index=False)
    # ---- summary pooled over folds per (variant, seed), then mean +- SD over seeds
    pool = {}
    for f in sorted((w / "runs").glob("fold*/*_s*/test_ellipse.csv")):
        v, s = f.parent.name.rsplit("_s", 1)
        pool.setdefault((v, int(s)), []).append(pd.read_csv(f))
    recs = []
    for (v, s), L in pool.items():
        d = pd.concat(L, ignore_index=True)
        for src in ["head", "mask"]:
            r = summarise_ellipse(d, src)
            if r:
                recs.append(dict(variant=v, seed=s, source=src, n_folds=len(L), **r))
    R = pd.DataFrame(recs)
    if not len(R):
        nb.log("no ellipse results"); return
    R = R[R.n_folds == R.n_folds.max()]
    R.to_csv(w / "results/ellipse_by_seed.csv", index=False)
    order = [v for v in nb.VARIANTS if v in set(R.variant)]
    ms = lambda x, d=2: f"{x.mean():.{d}f} $\\pm$ {x.std(ddof=1):.{d}f}" if len(x) > 1 else f"{x.mean():.{d}f}"
    lines = []
    for v in order:
        for src, lab in [("head", "ellipse head"), ("mask", "mask fit")]:
            g = R[(R.variant == v) & (R.source == src)]
            if not len(g):
                continue
            lines.append(f"{NAMES.get(v, v)} & {lab} & {len(g)} & {ms(g.a_med)} & {ms(g.b_med)} & {ms(g.d_med)} & {ms(g.d_rel_med, 1)} & {ms(g.d_bias)} & {ms(g.th_med, 1)} & {ms(g.coverage, 3)} \\\\")
    (w / "tables/tab_ellipse.tex").write_text(nb.texminus("\n".join(lines) + "\n"))
    nb.log("ellipse table written: " + str(w / "tables/tab_ellipse.tex"))
    print(R.groupby(["variant", "source"])[["a_med", "b_med", "d_med", "d_rel_med", "th_med", "coverage"]].mean().round(3).to_string())


def cmd_classic_summary(args):
    w = nb.wpaths(args)
    rows, units = [], []
    for v in ["classic", "pure", "else", "excuse", "gate", "frame"]:
        for s in sorted({p.parent.name.rsplit("_s", 1)[1] for p in (w / "runs").glob(f"fold*/{v}_s*/test_lpw.csv")}):
            L = [pd.read_csv(p, dtype={"subject": str, "video": str}) for p in sorted((w / "runs").glob(f"fold*/{v}_s{s}/test_lpw.csv"))]
            d = pd.concat(L, ignore_index=True)
            e = d.err_reg_px.values
            det = e < 1e3  # undetected frames were scored as 1e4 px
            rows.append(dict(variant=v, seed=int(s), n_folds=len(L), frames=len(e), detection_rate=det.mean(),
                             median_all_px=np.median(e), pdr5_all=(e <= 5).mean(), pdr10_all=(e <= 10).mean(),
                             median_detected_px=np.median(e[det]) if det.any() else np.nan,
                             mean_detected_px=e[det].mean() if det.any() else np.nan,
                             pdr5_detected=(e[det] <= 5).mean() if det.any() else np.nan))
            for sub, sd in d.groupby("subject"):
                ee = sd.err_reg_px.values; dt = ee < 1e3
                units.append(dict(variant=v, seed=int(s), unit=sub, median_detected_px=np.median(ee[dt]) if dt.any() else np.nan,
                                  detection_rate=dt.mean(), pdr5=(ee <= 5).mean()))
    D = pd.DataFrame(rows)
    if not len(D):
        nb.log("no detector results"); return
    D = D[D.n_folds == D.n_folds.max()]
    U = pd.DataFrame(units)
    D.to_csv(w / "results/classical_summary.csv", index=False); U.to_csv(w / "results/classical_by_subject.csv", index=False)
    lines = []
    for v in ["classic", "pure", "else", "excuse", "frame", "gate"]:
        g = D[D.variant == v]
        if not len(g):
            continue
        u = U[U.variant == v].groupby("unit").median_detected_px.mean()
        lines.append(f"{NAMES.get(v, v)} & {g.detection_rate.mean():.3f} & {g.median_detected_px.mean():.2f} & {g.mean_detected_px.mean():.2f} & "
                     f"{g.pdr5_detected.mean():.3f} & {g.pdr5_all.mean():.3f} & {g.median_all_px.mean():.2f} & {u.mean():.2f} \\\\")
    (w / "tables/tab_classical.tex").write_text(nb.texminus("\n".join(lines) + "\n"))
    print(D.groupby("variant")[["detection_rate", "median_detected_px", "mean_detected_px", "pdr5_detected", "pdr5_all", "median_all_px"]].mean().round(3).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["ellipse", "classic_summary"])
    p.add_argument("--data_root", default="~/Downloads/NeuroSight/legacy_original")
    p.add_argument("--work", default="~/Downloads/NeuroSight/benchmark_v12/work")
    p.add_argument("--device", default="auto")
    p.add_argument("--eval_bs", type=int, default=32)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="smoke test: only the first N test frames per run")
    a = p.parse_args()
    nb.DATA_ROOT = Path(a.data_root).expanduser().resolve()
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
