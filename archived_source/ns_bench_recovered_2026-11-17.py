#!/usr/bin/env python3
"""
Leakage-controlled benchmark for temporally gated multi-task eye segmentation
and pupil-centre localisation (OpenEDS dense masks + LPW centre labels).

One file, sub-commands run in order by run_all.sh:

  inventory  scan datasets, SHA-256 + dHash every OpenEDS image, find subject ids
  splits     deduplicate, build participant/group-disjoint splits, assert zero overlap
  cache      decode everything once into uint8 memmaps at network resolution
  timing     estimate seconds per training step on this machine
  train      train one variant (fusion, supervision, sources, seed)
  eval       evaluate one checkpoint on the frozen test split (+ examples)
  classic    tuned classical dark-pupil baseline on LPW (no learning)
  robust     controlled corruptions on test subsets
  deploy     PyTorch vs ONNX parity and latency
  stats      seed/participant aggregation, bootstrap CIs, Wilcoxon, Holm -> tables
  plots      all result figures

Label convention (native OpenEDS 2019): 0 background, 1 sclera, 2 iris, 3 pupil.
"""
from __future__ import annotations

import argparse, hashlib, json, math, os, random, re, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
VID_EXT = [".avi", ".mp4", ".mov", ".mkv"]
CLASSES = ["background", "sclera", "iris", "pupil"]
PUPIL = 3
STR = {c: str for c in ["stem", "user_id", "sha256", "dhash", "group", "folder", "subject", "video", "split", "unit"]}
FG = [1, 2, 3]

# ----------------------------------------------------------------------------- utils

def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def nsort(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def sha256_file(p, buf=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def dhash(gray, size=16):
    g = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return "".join("1" if b else "0" for b in bits)


def read_gray(p):
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None:
        from PIL import Image
        img = np.array(Image.open(p).convert("L"))
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def read_mask(p):
    p = Path(p)
    m = np.load(p) if p.suffix == ".npy" else cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(p)
    if m.ndim == 3:
        m = m[..., 0]
    m = np.asarray(m)
    u = set(np.unique(m).tolist())
    if not u.issubset({0, 1, 2, 3}):
        raise ValueError(f"unexpected mask values {sorted(u)[:10]} in {p}")
    return m.astype(np.uint8)


def ellipse_from_mask(mask, cls=PUPIL):
    """Fit ellipse to the boundary of the largest connected region of `cls`.
    Returns (cx, cy, a, b, theta_rad) in mask pixel units with a>=b semi-axes, or None."""
    b = (mask == cls).astype(np.uint8)
    if b.sum() < 12:
        return None
    cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    if len(c) < 6:
        return None
    (cx, cy), (w, h), ang = cv2.fitEllipse(c.reshape(-1, 2).astype(np.float32))
    a, bb = w / 2.0, h / 2.0
    th = math.radians(ang)
    if bb > a:
        a, bb = bb, a
        th += math.pi / 2
    th = (th + math.pi) % math.pi
    return float(cx), float(cy), float(a), float(bb), float(th)


def wpaths(args):
    w = Path(args.work).expanduser().resolve()
    for d in ["inventory", "splits", "cache", "runs", "results", "tables", "figures", "logs"]:
        (w / d).mkdir(parents=True, exist_ok=True)
    return w

# ----------------------------------------------------------------------------- inventory
DATA_ROOT = Path(".")


def absd(rel):
    """Resolve a dataset-relative path (portable between machines)."""
    return str(DATA_ROOT / rel)


def openeds_base(root: Path):
    for c in [root / "openEDS" / "openEDS", root / "openEDS", root]:
        if (c / "images.txt").exists():
            return c
    raise FileNotFoundError("OpenEDS images.txt (OpenEDS2020 sequence layout) not found under " + str(root))


def thumb(gray):
    t = cv2.resize(gray, (32, 20), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return (t - t.mean()) / (t.std() + 1e-6)


def lpw_items(root: Path):
    items = []
    for txt in sorted(root.rglob("*.txt"), key=nsort):
        if "readme" in txt.name.lower() or "_frame_cache" in str(txt):
            continue
        vid = next((txt.with_suffix(e) for e in VID_EXT if txt.with_suffix(e).exists()), None)
        if vid is None:
            continue
        rows = []
        for line in txt.read_text(errors="ignore").splitlines():
            v = line.strip().replace(",", " ").split()
            if len(v) >= 2:
                try:
                    rows.append((float(v[0]), float(v[1])))
                except ValueError:
                    pass
        if rows:
            items.append(dict(subject=txt.parent.name, video=txt.stem, video_path=str(vid.relative_to(DATA_ROOT)), labels=rows))
    return items


def cmd_inventory(args):
    """OpenEDS2020 Track-2 sequence layout: S_k/<i>.png frames (5 Hz), S_k/label_<i>.npy sparse human
    annotations, and optional S_k/<i>.npy dense machine-generated labels (released with the event-based
    derivative of the dataset). Every frame is hashed (SHA-256), perceptually hashed (dHash) and thumbnailed."""
    w = wpaths(args)
    rep = {"data_root": str(DATA_ROOT)}
    oe = DATA_ROOT / "OpenEDS"
    if oe.exists():
        base = openeds_base(oe)
        lines = [l.strip() for l in (base / "images.txt").read_text().splitlines() if l.strip()]
        human_list = {l.strip() for l in (base / "labels.txt").read_text().splitlines() if l.strip()} if (base / "labels.txt").exists() else set()
        rows, th = [], []
        for k, rel in enumerate(lines):
            p = base / rel
            seq, fn = rel.split("/")[0], Path(rel).stem
            if not p.exists():
                rows.append(dict(seq=seq, frame=int(fn), image=str(p.relative_to(DATA_ROOT)), on_disk=0)); th.append(np.zeros(640, np.float32)); continue
            img = read_gray(p)
            dense = base / seq / f"{fn}.npy"; human = base / seq / f"label_{fn}.npy"
            rows.append(dict(seq=seq, frame=int(fn), image=str(p.relative_to(DATA_ROOT)), on_disk=1,
                             dense=str(dense.relative_to(DATA_ROOT)) if dense.exists() else "",
                             human=str(human.relative_to(DATA_ROOT)) if human.exists() else "",
                             human_listed=int(f"{seq}/label_{fn}.npy" in human_list),
                             sha256=sha256_file(p), dhash=dhash(img), H0=img.shape[0], W0=img.shape[1]))
            th.append(thumb(img))
            if (k + 1) % 2000 == 0:
                log(f"  OpenEDS inventory {k+1}/{len(lines)}")
        df = pd.DataFrame(rows)
        np.save(w / "inventory/openeds_thumbs.npy", np.stack(th).astype(np.float32))
        df.to_csv(w / "inventory/openeds_inventory.csv", index=False)
        d = df[df.on_disk == 1]
        # agreement between dense machine labels and human labels on frames that have both
        agree = []
        for r in d[(d.human != "") & (d.dense != "")].itertuples():
            a, b = read_mask(absd(r.human)), read_mask(absd(r.dense))
            agree.append(dict(seq=r.seq, frame=r.frame, pixel_agreement=float((a == b).mean()),
                              pupil_iou=float(((a == 3) & (b == 3)).sum() / max(((a == 3) | (b == 3)).sum(), 1))))
        A = pd.DataFrame(agree); A.to_csv(w / "inventory/dense_vs_human_agreement.csv", index=False)
        rep["openeds"] = dict(layout="OpenEDS2020 Track-2 sequences", listed_frames=len(df), frames_on_disk=int(len(d)),
                              sequences_listed=int(df.seq.nunique()), sequences_on_disk=int(d.seq.nunique()),
                              human_labels_listed=len(human_list), human_labels_on_disk=int((d.human != "").sum()),
                              dense_labels_on_disk=int((d.dense != "").sum()), unique_sha256=int(d.sha256.nunique()),
                              unique_dhash=int(d.dhash.nunique()), resolutions={f"{a}x{b}": int(n) for (a, b), n in d.groupby(["H0", "W0"]).size().items()},
                              dense_vs_human_pixel_agreement_median=float(A.pixel_agreement.median()) if len(A) else None,
                              dense_vs_human_pupil_iou_median=float(A.pupil_iou.median()) if len(A) else None,
                              dense_identical_to_human=int((A.pixel_agreement == 1).sum()) if len(A) else None)
        legacy = base / "train" / "images"
        if legacy.exists():
            rep["openeds"]["legacy_flat_folders"] = {s: len(list((base / s / "images").glob("*"))) for s in ["train", "validation", "test"] if (base / s / "images").exists()}
    lp = DATA_ROOT / "LPW"
    if lp.exists():
        rows = []
        for x in lpw_items(lp):
            cap = cv2.VideoCapture(absd(x["video_path"]))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); W0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            lab = np.array(x["labels"])
            valid = (lab[:, 0] > 0) & (lab[:, 1] > 0) & (lab[:, 0] < W0) & (lab[:, 1] < H0)
            rows.append(dict(subject=x["subject"], video=x["video"], video_path=x["video_path"], frames_video=n,
                             labels=len(lab), valid_labels=int(valid.sum()), W0=W0, H0=H0, fps=fps))
        df = pd.DataFrame(rows)
        df.to_csv(w / "inventory/lpw_inventory.csv", index=False)
        rep["lpw"] = dict(subjects=int(df.subject.nunique()), videos=len(df), labelled_frames=int(df.labels.sum()),
                          valid_labels=int(df.valid_labels.sum()), resolutions={f"{a}x{b}": int(n) for (a, b), n in df.groupby(["H0", "W0"]).size().items()},
                          fps=sorted(df.fps.round(1).unique().tolist()), label_frame_mismatch=int((df.labels != df.frames_video).sum()))
    (w / "inventory/inventory_report.json").write_text(json.dumps(rep, indent=2, default=str))
    log(json.dumps(rep, indent=2, default=str)[:4000])

# ----------------------------------------------------------------------------- splits

def assign_groups(keys, fr, seed):
    keys = sorted(keys, key=nsort)
    rng = random.Random(seed)
    rng.shuffle(keys)
    n = len(keys)
    nt = max(1, round(n * fr[2])); nv = max(1, round(n * fr[1]))
    return {k: ("test" if i < nt else "val" if i < nt + nv else "train") for i, k in enumerate(keys)}


def cmd_splits(args):
    w = wpaths(args)
    rep = {}
    inv = w / "inventory/openeds_inventory.csv"
    if inv.exists():
        df = pd.read_csv(inv, dtype=STR, keep_default_na=False)
        df["on_disk"] = df.on_disk.astype(int); df["frame"] = df.frame.astype(int)
        th = np.load(w / "inventory/openeds_thumbs.npy")
        d = df[df.on_disk == 1].copy()
        # 1) conservative identity grouping: sequences with near-identical mean appearance are merged
        seqs = sorted(d.seq.unique(), key=nsort)
        M = np.stack([th[d.index[d.seq == s]].mean(0) for s in seqs])
        M = (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-6)
        C = M @ M.T / M.shape[1]
        par = list(range(len(seqs)))

        def f(x):
            while par[x] != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        for i in range(len(seqs)):
            for j in range(i + 1, len(seqs)):
                if C[i, j] > args.seq_merge_corr:
                    par[f(i)] = f(j)
        # 2) any exact or perceptual duplicate across sequences also merges them
        for col in ["sha256", "dhash"]:
            for _, g in d.groupby(col).seq:
                u = sorted(set(g))
                for s in u[1:]:
                    par[f(seqs.index(s))] = f(seqs.index(u[0]))
        gid = {s: f"G{f(i):03d}" for i, s in enumerate(seqs)}
        d["group"] = d.seq.map(gid)
        amap = assign_groups(d.group.unique().tolist(), (0.70, 0.15, 0.15), args.seed)
        d["split"] = d.group.map(amap)
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
            for col in ["sha256", "dhash", "seq", "group"]:
                inter = set(d[d.split == a][col]) & set(d[d.split == b][col])
                assert not inter, f"OpenEDS {a}/{b} overlap on {col}: {len(inter)}"
        d.to_csv(w / "splits/openeds_split.csv", index=False)
        oe_groups = sorted(d.group.unique(), key=nsort)
        hum = d[d.human != ""]
        rep["openeds"] = dict(grouping=f"sequence clusters: mean-appearance correlation > {args.seq_merge_corr} or any shared SHA-256/dHash",
                              sequences=len(seqs), groups=int(d.group.nunique()),
                              groups_per_split=d.groupby("split").group.nunique().to_dict(),
                              sequences_per_split=d.groupby("split").seq.nunique().to_dict(),
                              frames_per_split=d.split.value_counts().to_dict(),
                              human_labelled_per_split=hum.split.value_counts().to_dict(),
                              overlap_checks="SHA-256, dHash, sequence and group disjoint across all split pairs (asserted)")
    inv = w / "inventory/lpw_inventory.csv"
    if inv.exists():
        lp = pd.read_csv(inv, dtype={"subject": str, "video": str})
        subs = sorted(lp.subject.unique(), key=nsort)
        if args.lpw_test_subjects:
            test = [s.strip() for s in args.lpw_test_subjects.split(",")]
            rest = [s for s in subs if s not in test]
            random.Random(args.seed).shuffle(rest)
            val = rest[:args.lpw_val_n]
        else:
            sh = subs[:]; random.Random(args.seed).shuffle(sh)
            test, val = sh[:args.lpw_test_n], sh[args.lpw_test_n:args.lpw_test_n + args.lpw_val_n]
        lp["split"] = lp.subject.map(lambda s: "test" if s in test else "val" if s in val else "train")
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
            assert not (set(lp[lp.split == a].subject) & set(lp[lp.split == b].subject)), "LPW subject overlap"
        lp.to_csv(w / "splits/lpw_split.csv", index=False)
        lp_subjects = subs
        rep["lpw"] = dict(test_subjects=sorted(test, key=nsort), val_subjects=sorted(val, key=nsort),
                          train_subjects=sorted(set(subs) - set(test) - set(val), key=nsort),
                          videos=lp.split.value_counts().to_dict(), valid_frames=lp.groupby("split").valid_labels.sum().to_dict(),
                          overlap_checks="participant disjoint (asserted)")
    # ---- K-fold grouped cross-validation: every participant / sequence-group is tested exactly once
    folds = {"openeds": {}, "lpw": {}}
    K = args.nfolds
    if "openeds" in rep:
        g = oe_groups[:]; random.Random(args.seed).shuffle(g)
        chunks = [g[i::K] for i in range(K)]
        for k in range(K):
            rest = [x for x in g if x not in chunks[k]]
            nv = max(1, round(0.15 * len(rest)))
            folds["openeds"][k] = {x: ("test" if x in chunks[k] else "val" if x in rest[:nv] else "train") for x in g}
        hum = d[d.human != ""].groupby("group").size()
        rep["openeds"]["folds"] = {k: {s_: int(sum(hum.get(x, 0) for x, sp in folds["openeds"][k].items() if sp == s_)) for s_ in ["train", "val", "test"]} for k in range(K)}
    if "lpw" in rep:
        sh = lp_subjects[:]; random.Random(args.seed + 1).shuffle(sh)
        chunks = [sh[i::K] for i in range(K)]
        for k in range(K):
            rest = [x for x in sh if x not in chunks[k]]
            folds["lpw"][k] = {x: ("test" if x in chunks[k] else "val" if x in rest[:args.lpw_val_n] else "train") for x in sh}
        rep["lpw"]["folds"] = {k: {s_: sorted([x for x, sp in folds["lpw"][k].items() if sp == s_], key=nsort) for s_ in ["test", "val"]} for k in range(K)}
    for k in range(K):
        for ds in folds:
            m = folds[ds].get(k, {})
            for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
                assert not ({x for x, v in m.items() if v == a} & {x for x, v in m.items() if v == b})
    for ds in folds:
        tested = [x for k in range(K) for x, v in folds[ds].get(k, {}).items() if v == "test"]
        assert len(tested) == len(set(tested)), f"{ds}: unit tested twice"
    rep["nfolds"] = K
    (w / "splits/folds.json").write_text(json.dumps(folds, indent=1))
    (w / "splits/split_report.json").write_text(json.dumps(rep, indent=2, default=str))
    log(json.dumps(rep, indent=2, default=str))

# ----------------------------------------------------------------------------- cache

def cmd_cache(args):
    w = wpaths(args)
    S = args.img_size
    sp = w / "splits/openeds_split.csv"
    if sp.exists():
        df = pd.read_csv(sp, dtype=STR, keep_default_na=False)
        df["frame"] = df.frame.astype(int)
        df = df.sort_values(["seq", "frame"], key=lambda s: s.map(lambda x: int(re.sub(r"\D", "", str(x)) or 0))).reset_index(drop=True)
        N = len(df)
        X = np.lib.format.open_memmap(w / "cache/openeds_img.npy", "w+", np.uint8, (N, S, S))
        MD = np.lib.format.open_memmap(w / "cache/openeds_dense.npy", "w+", np.uint8, (N, S, S))
        MH = np.lib.format.open_memmap(w / "cache/openeds_human.npy", "w+", np.uint8, (N, S, S))
        geo = np.full((N, 6), np.nan, np.float32)
        for i, r in df.iterrows():
            img = read_gray(absd(r.image)); X[i] = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
            ref = None
            if r.dense:
                m = read_mask(absd(r.dense)); MD[i] = cv2.resize(m, (S, S), interpolation=cv2.INTER_NEAREST); ref = m
            if r.human:
                m = read_mask(absd(r.human)); MH[i] = cv2.resize(m, (S, S), interpolation=cv2.INTER_NEAREST); ref = m
            if ref is not None:
                e = ellipse_from_mask(ref); en = ellipse_from_mask(cv2.resize(ref, (S, S), interpolation=cv2.INTER_NEAREST))
                geo[i] = [e[0], e[1], en[2], en[3], en[4], 1] if (e is not None and en is not None) else [np.nan] * 5 + [0]
            if (i + 1) % 2000 == 0:
                log(f"OpenEDS cache {i+1}/{N}")
        X.flush(); MD.flush(); MH.flush()
        df["gcx"], df["gcy"], df["ga"], df["gb"], df["gth"], df["gvalid"] = geo.T
        df["has_dense"] = (df.dense != "").astype(int); df["has_human"] = (df.human != "").astype(int)
        df["idx"] = np.arange(N)
        first = df.groupby("seq").idx.transform("min"); last = df.groupby("seq").idx.transform("max")
        df["vstart"], df["vend"] = first, last
        df.to_csv(w / "cache/openeds_meta.csv", index=False)
        log(f"OpenEDS cached: {N} frames, {int(df.has_human.sum())} human-labelled")
    sp = w / "splits/lpw_split.csv"
    if sp.exists():
        lp = pd.read_csv(sp, dtype={"subject": str, "video": str})
        items = {(x["subject"], x["video"]): x for x in lpw_items(DATA_ROOT / "LPW")}
        total = int(sum(min(r.frames_video, r.labels) for r in lp.itertuples()))
        X = np.lib.format.open_memmap(w / "cache/lpw_img.npy", "w+", np.uint8, (total, S, S))
        rows, k = [], 0
        for r in lp.itertuples():
            lab = items[(r.subject, r.video)]["labels"]
            n = min(r.frames_video, len(lab))
            cap = cv2.VideoCapture(absd(r.video_path))
            start = k
            for fidx in range(n):
                ok, fr = cap.read()
                if not ok:
                    fr = np.zeros((r.H0, r.W0), np.uint8)
                elif fr.ndim == 3:
                    fr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                X[k] = cv2.resize(fr, (S, S), interpolation=cv2.INTER_AREA)
                cx, cy = lab[fidx]
                v = int(0 < cx < r.W0 and 0 < cy < r.H0)
                rows.append((k, r.subject, r.video, fidx, cx, cy, v, r.W0, r.H0, r.split, start, start + n - 1))
                k += 1
            cap.release()
            log(f"LPW cached subject {r.subject} video {r.video}: {n} frames")
        X.flush()
        pd.DataFrame(rows, columns=["idx", "subject", "video", "frame", "cx", "cy", "valid", "W0", "H0", "split", "vstart", "vend"]).to_csv(w / "cache/lpw_meta.csv", index=False)
        log(f"LPW cached: {k}")
# ----------------------------------------------------------------------------- model

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_device(pref="auto"):
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.GroupNorm(min(8, o), o), nn.SiLU(),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.GroupNorm(min(8, o), o), nn.SiLU())

    def forward(self, x):
        return self.net(x)


class EyeNet(nn.Module):
    """Shared-encoder U-Net with bottleneck temporal fusion and a geometry head.
    fusion: 'frame' (central frame only), 'mean' (temporal mean), 'gate' (learned gate)."""

    def __init__(self, base=32, classes=4, fusion="gate", center="softargmax"):
        super().__init__()
        self.fusion = fusion
        self.center = center
        b = base
        self.e1, self.e2, self.e3, self.e4 = Block(1, b), Block(b, 2 * b), Block(2 * b, 4 * b), Block(4 * b, 8 * b)
        self.pool = nn.MaxPool2d(2)
        self.gate = nn.Conv2d(8 * b, 8 * b, 3, padding=1)
        self.up3, self.d3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, 2), Block(8 * b, 4 * b)
        self.up2, self.d2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, 2), Block(4 * b, 2 * b)
        self.up1, self.d1 = nn.ConvTranspose2d(2 * b, b, 2, 2), Block(2 * b, b)
        self.seg = nn.Conv2d(b, classes, 1)
        self.hm = nn.Conv2d(b, 1, 1)  # pupil-centre heatmap -> spatial soft-argmax (integral regression)
        self.head = nn.Sequential(nn.Linear(8 * b, 4 * b), nn.SiLU(), nn.Dropout(0.1), nn.Linear(4 * b, 6))

    def enc(self, x):
        f1 = self.e1(x); f2 = self.e2(self.pool(f1)); f3 = self.e3(self.pool(f2)); f4 = self.e4(self.pool(f3))
        return f1, f2, f3, f4

    def forward(self, x, mid: int = -1):
        # x: B,T,1,H,W ; mid = index of the target frame (centre for centred windows, last for causal)
        B, T = x.shape[:2]
        m = T // 2 if mid < 0 else mid
        if self.fusion == "frame" or T == 1:
            f1, f2, f3, f4 = self.enc(x[:, m])
            g = torch.ones_like(f4[:, :1, :1, :1])
        else:
            f1, f2, f3, fm = self.enc(x[:, m])
            others = [i for i in range(T) if i != m]
            rest = self.enc(x[:, others].reshape(B * (T - 1), *x.shape[2:]))[3].reshape(B, T - 1, *fm.shape[1:])
            fbar = (rest.sum(1) + fm) / T
            if self.fusion == "mean":
                f4, g = fbar, torch.zeros_like(fm[:, :1, :1, :1])
            else:
                gg = torch.sigmoid(self.gate(fbar))
                f4 = gg * fm + (1 - gg) * fbar
                g = gg.mean(dim=(1, 2, 3), keepdim=True)
        y = self.d3(torch.cat([self.up3(f4), f3], 1))
        y = self.d2(torch.cat([self.up2(y), f2], 1))
        y = self.d1(torch.cat([self.up1(y), f1], 1))
        h = self.head(F.adaptive_avg_pool2d(f4, 1).flatten(1))
        hm = self.hm(y).flatten(1).float()
        p = torch.softmax(hm, 1).view(B, 1, *y.shape[-2:])[:, 0]
        H, W = y.shape[-2:]
        xs = (torch.arange(W, device=y.device, dtype=p.dtype) + 0.5) / W
        ys = (torch.arange(H, device=y.device, dtype=p.dtype) + 0.5) / H
        c = torch.stack([(p.sum(1) * xs).sum(1), (p.sum(2) * ys).sum(1)], 1)
        if self.center != "softargmax":  # ablation: global-pooling regression of the centre (legacy design)
            c = torch.sigmoid(h[:, :2]).float()
        geo = torch.cat([c.to(h.dtype), torch.sigmoid(h[:, 2:4]), torch.tanh(h[:, 4:6])], 1)  # cx,cy (soft-argmax), a,b, cos2t, sin2t
        return self.seg(y), geo, g.flatten()


def soft_centroid(logits, cls=PUPIL):
    p = torch.softmax(logits.float(), 1)[:, cls]
    B, H, W = p.shape
    ys = (torch.arange(H, device=p.device, dtype=p.dtype) + 0.5) / H
    xs = (torch.arange(W, device=p.device, dtype=p.dtype) + 0.5) / W
    mass = p.sum((1, 2))
    cx = (p.sum(1) * xs).sum(1) / (mass + 1e-6)
    cy = (p.sum(2) * ys).sum(1) / (mass + 1e-6)
    return torch.stack([cx, cy], 1), mass / (H * W)


def hard_centroid(logits, cls=PUPIL):
    am = logits.argmax(1) == cls
    B, H, W = am.shape
    out = torch.full((B, 2), float("nan"), device=logits.device)
    ys, xs = torch.meshgrid(torch.arange(H, device=logits.device), torch.arange(W, device=logits.device), indexing="ij")
    cnt = am.sum((1, 2))
    ok = cnt > 0
    out[ok, 0] = ((am * (xs + 0.5)).sum((1, 2))[ok] / cnt[ok]) / W
    out[ok, 1] = ((am * (ys + 0.5)).sum((1, 2))[ok] / cnt[ok]) / H
    return out


# ----------------------------------------------------------------------------- RITnet baseline
# DenseNet2D of Chaudhary et al. (RITnet, ICCVW 2019), ported from github.com/AayushKrChaudhary/RITnet
# (MIT License, (c) 2019 the RITnet authors). Architecture unchanged; trained under this benchmark's protocol.

class _RDown(nn.Module):
    def __init__(s, i, o, down, p=0.2, gn=False):
        super().__init__()
        s.conv1 = nn.Conv2d(i, o, 3, padding=1); s.conv21 = nn.Conv2d(i + o, o, 1); s.conv22 = nn.Conv2d(o, o, 3, padding=1)
        s.conv31 = nn.Conv2d(i + 2 * o, o, 1); s.conv32 = nn.Conv2d(o, o, 3, padding=1)
        s.pool = nn.AvgPool2d(2) if down else None; s.relu = nn.LeakyReLU(); s.d = nn.ModuleList([nn.Dropout(p) for _ in range(3)]); s.bn = nn.GroupNorm(8, o) if gn else nn.BatchNorm2d(o)

    def forward(s, x):
        if s.pool is not None:
            x = s.pool(x)
        x1 = s.relu(s.d[0](s.conv1(x))); x21 = torch.cat((x, x1), 1)
        x22 = s.relu(s.d[1](s.conv22(s.conv21(x21)))); x31 = torch.cat((x21, x22), 1)
        return s.bn(s.relu(s.d[2](s.conv32(s.conv31(x31)))))


class _RUp(nn.Module):
    def __init__(s, sk, i, o, p=0.2):
        super().__init__()
        s.conv11 = nn.Conv2d(sk + i, o, 1); s.conv12 = nn.Conv2d(o, o, 3, padding=1)
        s.conv21 = nn.Conv2d(sk + i + o, o, 1); s.conv22 = nn.Conv2d(o, o, 3, padding=1)
        s.relu = nn.LeakyReLU(); s.d = nn.ModuleList([nn.Dropout(p) for _ in range(2)])

    def forward(s, prev, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest"); x = torch.cat((x, prev), 1)
        x1 = s.relu(s.d[0](s.conv12(s.conv11(x)))); x21 = torch.cat((x, x1), 1)
        return s.relu(s.d[1](s.conv22(s.conv21(x21))))


class RITnet(nn.Module):
    """mode 'seg': original task (segmentation only; centre = soft centroid of the pupil mask).
    mode 'mt': same backbone with this benchmark's soft-argmax centre head and ellipse head."""

    def __init__(s, mode="seg", c=32, classes=4, gn=False):
        super().__init__()
        s.mode = mode; s.fusion = "frame"; s.seg_only = mode == "seg"
        # gn=True replaces BatchNorm by GroupNorm(8) (normalisation ablation added in revision)
        s.down = nn.ModuleList([_RDown(1, c, False, gn=gn)] + [_RDown(c, c, True, gn=gn) for _ in range(4)])
        s.up = nn.ModuleList([_RUp(c, c, c) for _ in range(4)])
        s.drop = nn.Dropout(0.2); s.out = nn.Conv2d(c, classes, 1)
        s.hm = nn.Conv2d(c, 1, 1); s.head = nn.Sequential(nn.Linear(c, 64), nn.SiLU(), nn.Linear(64, 6))
        for m in s.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels; m.weight.data.normal_(0, math.sqrt(2.0 / n))
                if m.bias is not None: m.bias.data.zero_()

    def forward(s, x, mid: int = -1):
        B, T = x.shape[:2]
        x = x[:, T // 2 if mid < 0 else mid]
        f = [];  y = x
        for d in s.down:
            y = d(y); f.append(y)
        y = f[4]
        for k, u in enumerate(s.up):
            y = u(f[3 - k], y)
        seg = s.out(s.drop(y))
        if s.mode == "seg":
            c, _ = soft_centroid(seg)
            geo = torch.cat([c, torch.zeros(B, 4, device=x.device)], 1)
        else:
            H, W = y.shape[-2:]
            p = torch.softmax(s.hm(y).flatten(1).float(), 1).view(B, H, W)
            xs = (torch.arange(W, device=y.device, dtype=p.dtype) + 0.5) / W; ys = (torch.arange(H, device=y.device, dtype=p.dtype) + 0.5) / H
            c = torch.stack([(p.sum(1) * xs).sum(1), (p.sum(2) * ys).sum(1)], 1)
            h = s.head(F.adaptive_avg_pool2d(f[4], 1).flatten(1))
            geo = torch.cat([c.to(h.dtype), torch.sigmoid(h[:, 2:4]), torch.tanh(h[:, 4:6])], 1)
        return seg, geo, torch.ones(B, device=x.device)


# ----------------------------------------------------------------------------- data

class Store:
    def __init__(self, w: Path, fold: int = 0):
        self.w = w
        fm = json.loads((w / "splits/folds.json").read_text()) if (w / "splits/folds.json").exists() else {}
        f = w / "cache/openeds_meta.csv"
        self.oe_meta = None
        if f.exists():
            m = pd.read_csv(f, dtype=STR, keep_default_na=False)
            for c in ["frame", "has_dense", "has_human", "idx", "vstart", "vend"]:
                m[c] = m[c].astype(int)
            for c in ["gcx", "gcy", "ga", "gb", "gth", "gvalid", "H0", "W0"]:
                m[c] = pd.to_numeric(m[c], errors="coerce")
            if fm.get("openeds"):
                m["split"] = m.group.map(fm["openeds"][str(fold)])
            self.oe_meta = m
            self.oe_X = np.load(w / "cache/openeds_img.npy", mmap_mode="r")
            self.oe_D = np.load(w / "cache/openeds_dense.npy", mmap_mode="r")
            self.oe_H = np.load(w / "cache/openeds_human.npy", mmap_mode="r")
            self.oe_vs, self.oe_ve = m.vstart.values, m.vend.values
        f = w / "cache/lpw_meta.csv"
        self.lp_meta = pd.read_csv(f, dtype={"subject": str, "video": str}) if f.exists() else None
        if self.lp_meta is not None:
            if fm.get("lpw"):
                self.lp_meta["split"] = self.lp_meta.subject.map(fm["lpw"][str(fold)])
            self.lp_X = np.load(w / "cache/lpw_img.npy", mmap_mode="r")
            self.lp_vs = self.lp_meta.vstart.values; self.lp_ve = self.lp_meta.vend.values

    def oe_idx(self, split, labels="human"):
        m = self.oe_meta.split.values == split
        if labels == "human":
            m &= self.oe_meta.has_human.values == 1
        else:
            m &= (self.oe_meta.has_human.values == 1) | (self.oe_meta.has_dense.values == 1)
        return np.where(m)[0]

    def lp_idx(self, split, valid=True):
        m = self.lp_meta.split.values == split
        if valid:
            m &= self.lp_meta.valid.values == 1
        return np.where(m)[0]

    @staticmethod
    def window(i, T, causal, vs, ve):
        offs = range(-(T - 1), 1) if causal else range(-(T // 2), T - T // 2)
        return [int(np.clip(i + o, vs[i], ve[i])) for o in offs]

    def lp_window(self, i, T, causal):
        return self.window(i, T, causal, self.lp_vs, self.lp_ve)

    def batch_openeds(self, idx, T, causal=False):
        """Clips are real temporal neighbours inside the same OpenEDS2020 sequence (5 Hz).
        Target mask: human annotation when present, otherwise the dense machine label."""
        x = np.stack([np.stack([self.oe_X[j] for j in self.window(i, T, causal, self.oe_vs, self.oe_ve)]) for i in idx])[:, :, None]
        meta = self.oe_meta.iloc[idx]
        m = np.stack([self.oe_H[i] if meta.has_human.values[k] else self.oe_D[i] for k, i in enumerate(idx)]).astype(np.int64)
        S = x.shape[-1]
        geo = np.stack([meta.gcx.values / meta.W0.values, meta.gcy.values / meta.H0.values,
                        meta.ga.values / S, meta.gb.values / S,
                        np.cos(2 * meta.gth.values), np.sin(2 * meta.gth.values)], 1).astype(np.float32)
        gv = np.nan_to_num(meta.gvalid.values).astype(np.float32)
        return x, m, np.nan_to_num(geo), gv

    def batch_lpw(self, idx, T, causal):
        x = np.stack([np.stack([self.lp_X[j] for j in self.lp_window(i, T, causal)]) for i in idx])[:, :, None]
        meta = self.lp_meta.iloc[idx]
        c = np.stack([meta.cx.values / meta.W0.values, meta.cy.values / meta.H0.values], 1).astype(np.float32)
        return x, c


def to_t(x, dev):
    return (torch.from_numpy(np.ascontiguousarray(x)).to(dev).float() / 127.5 - 1.0)


def augment(x, flip_targets, gen):
    """x: B,T,1,H,W in [-1,1] (torch). Same random transform for every frame of a clip.
    Returns x and boolean flip vector."""
    B = x.shape[0]
    dev = x.device
    r = lambda *s: torch.rand(*s, generator=gen).to(dev)
    v = (x + 1) / 2
    gam = torch.where(r(B) < 0.5, 0.6 + r(B) * 1.0, torch.ones(B, device=dev)).view(B, 1, 1, 1, 1)
    v = v.clamp(1e-4, 1) ** gam
    con = torch.where(r(B) < 0.6, 0.7 + r(B) * 0.7, torch.ones(B, device=dev)).view(B, 1, 1, 1, 1)
    bri = torch.where(r(B) < 0.6, (r(B) - 0.5) * 0.25, torch.zeros(B, device=dev)).view(B, 1, 1, 1, 1)
    v = (v - 0.5) * con + 0.5 + bri
    nz = torch.where(r(B) < 0.35, r(B) * 0.05, torch.zeros(B, device=dev)).view(B, 1, 1, 1, 1)
    noise = torch.randn(x.shape, generator=gen).to(dev)
    v = v + noise * nz
    flip = r(B) < 0.5
    v = torch.where(flip.view(B, 1, 1, 1, 1), v.flip(-1), v)
    return v.clamp(0, 1) * 2 - 1, flip



def sl1(pred, target, beta=0.02, reduction="mean"):
    """Smooth-L1 written with elementwise ops (robust on MPS with non-contiguous inputs)."""
    d = (pred.float().contiguous() - target.float().contiguous()).abs()
    l = torch.where(d < beta, 0.5 * d * d / beta, d - 0.5 * beta)
    return l.mean() if reduction == "mean" else l

def dice_loss(logits, target, classes=4):
    p = torch.softmax(logits.float(), 1)
    oh = F.one_hot(target, classes).permute(0, 3, 1, 2).float()
    inter = (p * oh).sum((2, 3)); den = p.sum((2, 3)) + oh.sum((2, 3))
    d = 1 - (2 * inter + 1) / (den + 1)
    return d[:, 1:].mean()  # foreground classes


def pseudo_circle(c, S, dev):
    """Legacy LPW pseudo-mask: fixed-radius disc around the annotated centre (class pupil)."""
    B = c.shape[0]
    r = max(3.0, S * 0.045)
    ys, xs = torch.meshgrid(torch.arange(S, device=dev), torch.arange(S, device=dev), indexing="ij")
    d = (xs[None] + 0.5 - c[:, 0, None, None] * S) ** 2 + (ys[None] + 0.5 - c[:, 1, None, None] * S) ** 2
    return (d <= r * r).long() * PUPIL

# ----------------------------------------------------------------------------- train / eval core

VARIANTS = {
    # name: (fusion, T, sources, lpw_mode, cons_weight, causal, openeds_labels)
    "frame":       ("frame", 1, "joint", "center", 0.0, False, "dense"),
    "mean":        ("mean", 5, "joint", "center", 0.0, False, "dense"),
    "gate":        ("gate", 5, "joint", "center", 0.0, False, "dense"),
    "gate_cons":   ("gate", 5, "joint", "center", 0.5, False, "dense"),
    "gate_human":  ("gate", 5, "joint", "center", 0.0, False, "human"),
    "gate_pseudo": ("gate", 5, "joint", "pseudo", 0.0, False, "dense"),
    "gate_lpw":    ("gate", 5, "lpw", "center", 0.0, False, "dense"),
    "gate_openeds": ("gate", 5, "openeds", "center", 0.0, False, "dense"),
    "gate_T3":     ("gate", 3, "joint", "center", 0.0, False, "dense"),
    "gate_causal": ("gate", 5, "joint", "center", 0.0, True, "dense"),
    "gate_gap":    ("gate", 5, "joint", "center", 0.0, False, "dense", "gap"),
    "ritnet":      ("frame", 1, "openeds", "center", 0.0, False, "dense", "ritnet_seg"),
    "ritnet_mt":   ("frame", 1, "joint", "center", 0.0, False, "dense", "ritnet_mt"),
    "ritnet_mt_gn": ("frame", 1, "joint", "center", 0.0, False, "dense", "ritnet_mt_gn"),
}
EXTERNAL = ["classic", "pure", "else", "excuse"]   # learning-free LPW detectors (no checkpoints)


def build_model(cfg, base):
    center = cfg[7] if len(cfg) > 7 else "softargmax"
    if center.startswith("ritnet"):
        return RITnet(mode="seg" if center == "ritnet_seg" else "mt", gn=center.endswith("_gn"))
    return EyeNet(base=base, fusion=cfg[0], center=center)


@torch.no_grad()
def run_openeds(model, st, idx, T, dev, bs, full_res=False, keep_logits=False, causal=False):
    """Returns per-image rows with confusion counts (at net res, or original res if full_res)."""
    model.eval()
    rows, keep = [], {}
    for k in range(0, len(idx), bs):
        ii = idx[k:k + bs]
        x, m, geo, gv = st.batch_openeds(ii, T, causal)
        lg, g, gm = model(to_t(x, dev), (T - 1) if causal else -1)
        hc = hard_centroid(lg).cpu().numpy()
        g = g.cpu().numpy()
        for j, i in enumerate(ii):
            r = st.oe_meta.iloc[i]
            if full_res:
                l = F.interpolate(lg[j:j + 1].float(), size=(int(r.H0), int(r.W0)), mode="bilinear", align_corners=False)
                pred = l.argmax(1)[0].cpu().numpy().astype(np.uint8)
                gt = read_mask(absd(r.human))
            else:
                pred = lg[j].argmax(0).cpu().numpy().astype(np.uint8); gt = m[j]
            cm = np.bincount(gt.astype(np.int64).ravel() * 4 + pred.ravel(), minlength=16).reshape(4, 4)
            row = dict(i=int(i), group=r.group, seq=r.seq, gate=float(gm[j]))
            for c in range(4):
                row[f"tp{c}"] = int(cm[c, c]); row[f"fp{c}"] = int(cm[:, c].sum() - cm[c, c]); row[f"fn{c}"] = int(cm[c, :].sum() - cm[c, c])
            if r.gvalid == 1:
                row["err_reg_px"] = float(np.hypot(g[j, 0] * r.W0 - r.gcx, g[j, 1] * r.H0 - r.gcy))
                row["err_seg_px"] = float(np.hypot(hc[j, 0] * r.W0 - r.gcx, hc[j, 1] * r.H0 - r.gcy)) if np.isfinite(hc[j, 0]) else np.nan
            rows.append(row)
            if keep_logits and len(keep) < 400:
                keep[int(i)] = pred if not full_res else cv2.resize(pred, (st.oe_X.shape[2], st.oe_X.shape[1]), interpolation=cv2.INTER_NEAREST)
    return pd.DataFrame(rows), keep


def miou_from(df, classes=FG):
    ious = {}
    for c in classes:
        tp, fp, fn = df[f"tp{c}"].sum(), df[f"fp{c}"].sum(), df[f"fn{c}"].sum()
        ious[c] = tp / max(tp + fp + fn, 1)
    return float(np.mean(list(ious.values()))), ious


@torch.no_grad()
def run_lpw(model, st, idx, T, causal, dev, bs, transform=None):
    model.eval()
    out = []
    for k in range(0, len(idx), bs):
        ii = idx[k:k + bs]
        x, c = st.batch_lpw(ii, T, causal)
        if transform is not None:
            x = transform(x)
        mid = T - 1 if causal else -1
        lg, g, gm = model(to_t(x, dev), mid)
        hc = hard_centroid(lg).cpu().numpy(); g = g.cpu().numpy(); gm = gm.cpu().numpy()
        meta = st.lp_meta.iloc[ii]
        W0, H0 = meta.W0.values, meta.H0.values
        er = np.hypot(g[:, 0] * W0 - meta.cx.values, g[:, 1] * H0 - meta.cy.values)
        es = np.hypot(hc[:, 0] * W0 - meta.cx.values, hc[:, 1] * H0 - meta.cy.values)
        out.append(pd.DataFrame(dict(i=ii, subject=meta.subject.values, video=meta.video.values, frame=meta.frame.values,
                                     px=g[:, 0] * W0, py=g[:, 1] * H0, err_reg_px=er, err_seg_px=es, gate=gm)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def cmd_train(args):
    w = wpaths(args)
    cfg = VARIANTS[args.variant]
    fusion, T, sources, lpw_mode, lam_k, causal, oe_labels = cfg[:7]
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    dev = get_device(args.device)
    st = Store(w, args.fold)
    rd = w / "runs" / f"fold{args.fold}" / f"{args.variant}_s{args.seed}"
    rd.mkdir(parents=True, exist_ok=True)
    if (rd / "best.pt").exists() and (rd / "done.json").exists() and not args.overwrite:
        log(f"skip {rd.name}: done"); return
    model = build_model(cfg, args.base).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 300) * (0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)) * 0.97 + 0.03))
    use_oe = sources in ("joint", "openeds") and st.oe_meta is not None
    use_lp = sources in ("joint", "lpw") and st.lp_meta is not None
    tr_oe = st.oe_idx("train", oe_labels) if use_oe else None
    tr_lp = st.lp_idx("train") if use_lp else None
    va_oe = st.oe_idx("val") if st.oe_meta is not None else None
    va_lp = st.lp_idx("val") if st.lp_meta is not None else None
    rng = np.random.default_rng(args.seed)
    if va_oe is not None and len(va_oe) > args.val_max:
        va_oe = np.sort(rng.choice(va_oe, args.val_max, replace=False))
    if va_lp is not None and len(va_lp) > args.val_max:
        va_lp = np.sort(rng.choice(va_lp, args.val_max, replace=False))
    gen = torch.Generator().manual_seed(args.seed)
    hist, best, best_step, bad = [], -1e9, -1, 0
    nb = args.batch // 2 if (use_oe and use_lp) else args.batch
    S = args.img_size
    t0 = time.time()
    for step in range(args.steps):
        model.train()
        loss = torch.zeros((), device=dev); parts = {}
        xs, kinds = [], []
        if use_oe:
            ii = rng.choice(tr_oe, nb)
            x, m, geo, gv = st.batch_openeds(ii, T, causal)
            xs.append(x); kinds.append(("oe", m, geo, gv))
        if use_lp:
            ii = rng.choice(tr_lp, nb)
            x, c = st.batch_lpw(ii, T, causal)
            xs.append(x); kinds.append(("lp", c))
        X = to_t(np.concatenate(xs, 0), dev)
        X, flip = augment(X, None, gen)
        lg, g, _ = model(X, (T - 1) if causal else -1)
        off = 0
        for kd in kinds:
            sl = slice(off, off + nb); off += nb
            fl = flip[sl]
            if kd[0] == "oe":
                m = torch.from_numpy(kd[1]).to(dev)
                m = torch.where(fl.view(-1, 1, 1), m.flip(-1), m)
                geo = torch.from_numpy(kd[2]).to(dev).clone(); gv = torch.from_numpy(kd[3]).to(dev)
                geo[:, 0] = torch.where(fl, 1 - geo[:, 0], geo[:, 0]); geo[:, 5] = torch.where(fl, -geo[:, 5], geo[:, 5])
                l_ce = F.cross_entropy(lg[sl].float(), m); l_d = dice_loss(lg[sl], m)
                lgeo = sl1(g[sl], geo, 0.02, reduction="none")
                l_c = (lgeo[:, :2].mean(1) * gv).sum() / gv.sum().clamp_min(1)
                l_e = (lgeo[:, 2:].mean(1) * gv).sum() / gv.sum().clamp_min(1)
                if getattr(model, "seg_only", False):
                    l_c = l_e = torch.zeros((), device=dev)
                loss = loss + l_ce + l_d + args.lam_c * l_c + args.lam_e * l_e
                parts.update(oe_ce=l_ce.item(), oe_dice=l_d.item(), oe_c=l_c.item(), oe_e=l_e.item())
            else:
                c = torch.from_numpy(kd[1]).to(dev).clone()
                c[:, 0] = torch.where(fl, 1 - c[:, 0], c[:, 0])
                l_c = sl1(g[sl, :2], c, 0.02)
                loss = loss + args.lam_c * l_c
                parts["lp_c"] = l_c.item()
                if lpw_mode == "pseudo":
                    pm = pseudo_circle(c, S, dev)
                    l_ps = F.cross_entropy(lg[sl].float(), pm) + dice_loss(lg[sl], pm)
                    r = max(3.0, S * 0.045) / S
                    l_pe = sl1(g[sl, 2:4], torch.full_like(g[sl, 2:4], r), 0.02)
                    loss = loss + l_ps + args.lam_e * l_pe
                    parts["lp_pseudo"] = l_ps.item()
        if lam_k > 0:
            sc, mass = soft_centroid(lg)
            wgt = (mass > 2e-4).float()
            l_k = ((sc - g[:, :2].float().contiguous()).abs().sum(1) * wgt).sum() / wgt.sum().clamp_min(1)
            loss = loss + lam_k * l_k
            parts["cons"] = l_k.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite loss")
        if (step + 1) % 50 == 0:
            log(f"{rd.name} step {step+1}/{args.steps} loss {loss.item():.4f} " + " ".join(f"{k}={v:.3f}" for k, v in parts.items()) + f" ({(time.time()-t0)/(step+1):.2f}s/step)")
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            rec = dict(step=step + 1, loss=loss.item(), **parts)
            score = 0.0
            if va_oe is not None and len(va_oe):
                d, _ = run_openeds(model, st, va_oe, T, dev, args.eval_bs, causal=causal)
                rec["val_oe_miou"] = miou_from(d)[0]
                if use_oe: score += rec["val_oe_miou"]
            if va_lp is not None and len(va_lp):
                d = run_lpw(model, st, va_lp, T, causal, dev, args.eval_bs)
                rec["val_lp_median_px"] = float(np.median(d.err_reg_px))
                if use_lp: score -= rec["val_lp_median_px"] / 100.0
            rec["select_score"] = score
            hist.append(rec)
            pd.DataFrame(hist).to_csv(rd / "history.csv", index=False)
            log(f"  VAL {rec}")
            if score > best + 1e-6:
                best, best_step, bad = score, step + 1, 0
                torch.save(dict(model=model.state_dict(), variant=args.variant, cfg=cfg, base=args.base, step=step + 1, seed=args.seed), rd / "best.pt")
            else:
                bad += 1
                if args.patience and bad >= args.patience:
                    log("early stop"); break
    (rd / "done.json").write_text(json.dumps(dict(variant=args.variant, seed=args.seed, best_step=best_step, best_score=best,
                                                    steps_run=step + 1, seconds=time.time() - t0, device=str(dev),
                                                    params=sum(p.numel() for p in model.parameters()),
                                                    selection_rule="val OpenEDS fg-mIoU (if trained on OpenEDS) minus val LPW median px/100 (if trained on LPW)"), indent=2))


def load_model(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(ck["cfg"], ck["base"])
    m.load_state_dict(ck["model"]); m.to(dev).eval()
    return m, ck


def cmd_eval(args):
    w = wpaths(args)
    dev = get_device(args.device)
    stores = {}
    for rd in sorted((w / "runs").glob("fold*/*_s*")):
        if not (rd / "best.pt").exists():
            continue
        fk = int(rd.parent.name[4:])
        st = stores.setdefault(fk, Store(w, fk))
        if (rd / "test_lpw.csv").exists() and not args.overwrite:
            continue
        model, ck = load_model(rd / "best.pt", dev)
        fusion, T, sources, lpw_mode, lam_k, causal = ck["cfg"][:6]
        log(f"eval {rd.name}")
        if st.oe_meta is not None:
            te = st.oe_idx("test")
            d, keep = run_openeds(model, st, te, T, dev, args.eval_bs, full_res=not args.netres, keep_logits=True, causal=causal)
            d.to_csv(rd / "test_openeds.csv", index=False)
            if rd.name.endswith("_s" + str(args.example_seed)) and fk == args.fold:
                ks = sorted(keep)[:: max(1, len(keep) // 24)][:24]
                np.savez_compressed(rd / "examples_openeds.npz", idx=np.array(ks), pred=np.stack([keep[k] for k in ks]))
        if st.lp_meta is not None:
            te = st.lp_idx("test")[:: args.test_stride]
            d = run_lpw(model, st, te, T, causal, dev, args.eval_bs)
            d.to_csv(rd / "test_lpw.csv", index=False)


def classic_center(img, delta, kernel=7):
    """Dark-pupil baseline: blur, threshold at (min+delta), opening, largest blob nearest darkest point."""
    g = cv2.GaussianBlur(img, (kernel, kernel), 0)
    mn = float(np.percentile(g, 0.5))
    _, b = cv2.threshold(g, mn + delta, 255, cv2.THRESH_BINARY_INV)
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return np.nan, np.nan
    c = max(cs, key=cv2.contourArea)
    if len(c) >= 6:
        (cx, cy), _, _ = cv2.fitEllipse(c.reshape(-1, 2).astype(np.float32))
    else:
        M = cv2.moments(c); cx, cy = (M["m10"] / max(M["m00"], 1e-6), M["m01"] / max(M["m00"], 1e-6))
    return cx, cy


def cmd_classic(args):
    """Dark-pupil detector at original LPW resolution; threshold tuned on each fold's validation participants."""
    w = wpaths(args)
    vids = pd.read_csv(w / "splits/lpw_split.csv", dtype={"subject": str, "video": str}).set_index(["subject", "video"]).video_path
    K = json.loads((w / "splits/split_report.json").read_text()).get("nfolds", 1)
    for fk in range(K):
        st = Store(w, fk)
        meta = st.lp_meta
        rd = w / "runs" / f"fold{fk}" / "classic_s0"
        if (rd / "test_lpw.csv").exists() and not args.overwrite:
            continue

        def run(idx, delta):
            rows = []
            for vp_key, grp in meta.iloc[idx].groupby(["subject", "video"]):
                want = set(grp.frame.values); cap = cv2.VideoCapture(absd(vids.loc[vp_key]))
                byf = grp.set_index("frame")
                for f in range(int(grp.frame.max()) + 1):
                    ok, fr = cap.read()
                    if not ok:
                        break
                    if f not in want:
                        continue
                    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
                    r = byf.loc[f]
                    cx, cy = classic_center(g, delta)
                    rows.append(dict(i=int(r.idx), subject=vp_key[0], video=vp_key[1], frame=f, px=cx, py=cy,
                                     err_reg_px=float(np.hypot(cx - r.cx, cy - r.cy)) if np.isfinite(cx) else 1e4))
                cap.release()
            return pd.DataFrame(rows)
        va = st.lp_idx("val")[:: max(args.test_stride * 10, 10)]
        best = None
        for delta in args.classic_deltas:
            med = float(np.median(run(va, delta).err_reg_px))
            log(f"fold {fk} classic delta={delta}: val median {med:.2f}px")
            if best is None or med < best[1]:
                best = (delta, med)
        d = run(st.lp_idx("test")[:: args.test_stride], best[0])
        rd.mkdir(parents=True, exist_ok=True)
        d.to_csv(rd / "test_lpw.csv", index=False)
        (rd / "done.json").write_text(json.dumps(dict(variant="classic", tuned_delta=best[0], val_median_px=best[1])))
        log(f"fold {fk} classic test median {np.median(d.err_reg_px):.2f}px")

# ----------------------------------------------------------------------------- robustness

def corrupt(kind, sev, x, seed=0):
    """x: uint8 array (..., H, W). Severity 1..3."""
    rng = np.random.default_rng(seed)
    f = x.astype(np.float32)
    if kind == "dark":
        f = f * [0.7, 0.5, 0.3][sev - 1]
    elif kind == "contrast":
        f = (f - f.mean(axis=(-1, -2), keepdims=True)) * [0.6, 0.4, 0.25][sev - 1] + f.mean(axis=(-1, -2), keepdims=True)
    elif kind == "blur":
        k = [5, 9, 15][sev - 1]
        f = np.stack([cv2.GaussianBlur(a, (k, k), 0) for a in f.reshape(-1, *f.shape[-2:])]).reshape(f.shape)
    elif kind == "noise":
        f = f + rng.normal(0, [8, 16, 28][sev - 1], f.shape)
    elif kind == "lowres":
        s = [0.5, 0.33, 0.2][sev - 1]
        H, W = f.shape[-2:]
        f = np.stack([cv2.resize(cv2.resize(a, (max(4, int(W * s)), max(4, int(H * s))), interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_LINEAR)
                      for a in f.reshape(-1, H, W)]).reshape(f.shape)
    elif kind == "occlusion":
        H, W = f.shape[-2:]
        frac = [0.15, 0.3, 0.45][sev - 1]
        f = f.copy()
        flat = f.reshape(-1, *f.shape[-3:]) if f.ndim >= 3 else f[None]
        for clip in f.reshape(-1, *f.shape[-3:]) if f.ndim == 5 else [f]:
            pass
        # upper eyelid-like occlusion: top band of height frac*H (same for whole clip)
        f[..., : int(H * frac), :] = np.clip(f[..., : int(H * frac), :] * 0.25 + 40, 0, 255)
    return np.clip(f, 0, 255).astype(np.uint8)


def cmd_robust(args):
    w = wpaths(args)
    dev = get_device(args.device)
    st = Store(w, args.fold)
    rows = []
    kinds = ["dark", "contrast", "blur", "noise", "lowres", "occlusion"]
    for v in args.robust_variants:
        p = w / "runs" / f"fold{args.fold}" / f"{v}_s{args.example_seed}" / "best.pt"
        if not p.exists():
            continue
        model, ck = load_model(p, dev)
        _, T, _, _, _, causal = ck["cfg"][:6]
        lp = st.lp_idx("test")[:: args.robust_stride] if st.lp_meta is not None else []
        oe = st.oe_idx("test")[:: max(1, args.robust_stride // 10)] if st.oe_meta is not None else []
        for kind in ["clean"] + kinds:
            for sev in ([0] if kind == "clean" else [1, 2, 3]):
                tf = (lambda x, k=kind, s=sev: corrupt(k, s, x)) if kind != "clean" else None
                rec = dict(variant=v, kind=kind, severity=sev)
                if len(lp):
                    d = run_lpw(model, st, lp, T, causal, dev, args.eval_bs, transform=tf)
                    e = d.err_reg_px.values
                    rec.update(lpw_median_px=float(np.median(e)), lpw_pdr5=float((e <= 5).mean()), lpw_pdr10=float((e <= 10).mean()))
                if len(oe):
                    orig = st.oe_X
                    if tf is not None:
                        class _V:  # corrupted view of the image memmap
                            def __getitem__(s, i): return corrupt(kind, sev, orig[i][None])[0]
                            shape = orig.shape
                        st.oe_X = _V()
                    d, _ = run_openeds(model, st, oe, T, dev, args.eval_bs, causal=causal)
                    st.oe_X = orig
                    rec["openeds_miou"] = miou_from(d)[0]
                rows.append(rec); log(rec)
    pd.DataFrame(rows).to_csv(w / "results/robustness.csv", index=False)

# ----------------------------------------------------------------------------- deployment

def cmd_deploy(args):
    w = wpaths(args)
    dev = get_device(args.device)
    st = Store(w, args.fold)
    rows = []
    for v in args.deploy_variants:
        p = w / "runs" / f"fold{args.fold}" / f"{v}_s{args.example_seed}" / "best.pt"
        if not p.exists():
            continue
        model, ck = load_model(p, torch.device("cpu"))
        T = ck["cfg"][1]
        S = args.img_size
        params = sum(q.numel() for q in model.parameters())
        x = torch.randn(1, T, 1, S, S)
        # torch latency (CPU and accelerator)
        for d in sorted({"cpu", str(dev)}):
            mm = model.to(d)
            xx = x.to(d)
            with torch.no_grad():
                for _ in range(10): mm(xx)
                if d == "mps": torch.mps.synchronize()
                ts = []
                for _ in range(args.lat_iters):
                    t = time.perf_counter(); mm(xx)
                    if d == "mps": torch.mps.synchronize()
                    if d == "cuda": torch.cuda.synchronize()
                    ts.append((time.perf_counter() - t) * 1000)
            rows.append(dict(variant=v, runtime=f"PyTorch-{d}", T=T, params=params, median_ms=np.median(ts), p95_ms=np.percentile(ts, 95), fps=1000 / np.median(ts)))
        model.to("cpu")
        rec = dict(variant=v, runtime="ONNX-CPU", T=T, params=params)
        try:
            import onnxruntime as ort

            class Wrap(nn.Module):
                def __init__(s, m): super().__init__(); s.m = m
                def forward(s, x):
                    a, b, c = s.m(x); return a, b
            onx = p.parent / "model.onnx"
            torch.onnx.export(Wrap(model).eval(), x, str(onx), input_names=["clip"], output_names=["seg", "geo"], opset_version=17, dynamo=False)
            sess = ort.InferenceSession(str(onx), providers=["CPUExecutionProvider"])
            # parity on real test clips
            diffs, gdiffs, agree = [], [], []
            if st.lp_meta is not None:
                ii = st.lp_idx("test")[:: max(1, len(st.lp_idx("test")) // 64)][:64]
                xb, _ = st.batch_lpw(ii, T, False)
            else:
                ii = st.oe_idx("test")[:64]; xb = st.batch_openeds(ii, T)[0]
            for k in range(len(xb)):
                xt = to_t(xb[k:k + 1], torch.device("cpu"))
                with torch.no_grad():
                    a, b, _ = model(xt)
                oa, ob = sess.run(None, {"clip": xt.numpy()})
                diffs.append(np.abs(oa - a.numpy()).max()); gdiffs.append(np.abs(ob - b.numpy()).max())
                agree.append((oa.argmax(1) == a.numpy().argmax(1)).mean())
            ts = []
            xn = x.numpy()
            for _ in range(10): sess.run(None, {"clip": xn})
            for _ in range(args.lat_iters):
                t = time.perf_counter(); sess.run(None, {"clip": xn}); ts.append((time.perf_counter() - t) * 1000)
            rec.update(median_ms=np.median(ts), p95_ms=np.percentile(ts, 95), fps=1000 / np.median(ts),
                       max_abs_logit_diff=float(np.max(diffs)), max_abs_geo_diff=float(np.max(gdiffs)),
                       mask_agreement=float(np.mean(agree)), onnx_mb=onx.stat().st_size / 1e6)
        except Exception as e:
            rec["error"] = repr(e)[:200]
        rows.append(rec); log(rec)
    pd.DataFrame(rows).to_csv(w / "results/deployment.csv", index=False)

# ----------------------------------------------------------------------------- statistics

def boot_ci(d, B=10000, seed=0):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    if len(d) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bs = rng.choice(d, (B, len(d)), replace=True).mean(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def wilcoxon_p(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, float); d = d[np.isfinite(d) & (d != 0)]
    if len(d) < 2:
        return np.nan
    try:
        return float(wilcoxon(d, method="exact").pvalue) if len(d) <= 25 else float(wilcoxon(d).pvalue)
    except TypeError:
        return float(wilcoxon(d).pvalue)


def rank_biserial(d):
    d = np.asarray(d, float); d = d[np.isfinite(d) & (d != 0)]
    if not len(d):
        return np.nan
    from scipy.stats import rankdata
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def holm(ps):
    ps = np.asarray(ps, float); out = np.full_like(ps, np.nan)
    ok = np.where(np.isfinite(ps))[0]
    order = ok[np.argsort(ps[ok])]
    m = len(order); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i])); out[i] = run
    return out


def texminus(t):
    """Typographic minus for negative numbers in generated LaTeX (text mode)."""
    return re.sub(r"(?<![\w$\-^_])-(?=\d)", "$-$", t)


def fmt(x, d=3):
    return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def cmd_stats(args):
    w = wpaths(args)
    R = w / "results"; Tb = w / "tables"
    oe_rows, lp_rows, oe_unit, lp_unit, lp_vid = [], [], [], [], []
    # pool each (variant, seed) over the K test folds: every unit is evaluated exactly once
    pool_oe, pool_lp, nf = {}, {}, {}
    for rd in sorted((w / "runs").glob("fold*/*_s*")):
        v, s = rd.name.rsplit("_s", 1)
        if (rd / "test_openeds.csv").exists():
            pool_oe.setdefault((v, s), []).append(pd.read_csv(rd / "test_openeds.csv", dtype=STR))
        if (rd / "test_lpw.csv").exists():
            pool_lp.setdefault((v, s), []).append(pd.read_csv(rd / "test_lpw.csv", dtype={"subject": str, "video": str}))
            nf[(v, s)] = nf.get((v, s), 0) + 1
    for (v, s) in sorted(set(pool_oe) | set(pool_lp)):
        if (v, s) in pool_oe:
            d = pd.concat(pool_oe[(v, s)], ignore_index=True)
            for c in d.columns:
                if c[:2] in ("tp", "fp", "fn") or c in ("err_reg_px", "err_seg_px", "gate"):
                    d[c] = pd.to_numeric(d[c], errors="coerce")
            mi, ious = miou_from(d)
            mi4, _ = miou_from(d, [0, 1, 2, 3])
            dice = {c: 2 * d[f"tp{c}"].sum() / max(2 * d[f"tp{c}"].sum() + d[f"fp{c}"].sum() + d[f"fn{c}"].sum(), 1) for c in FG}
            oe_rows.append(dict(variant=v, seed=int(s), miou_fg=mi, miou_all=mi4, iou_sclera=ious[1], iou_iris=ious[2], iou_pupil=ious[3],
                                dice_pupil=dice[3], dice_mean=np.mean(list(dice.values())),
                                center_reg_med_px=d.err_reg_px.median() if "err_reg_px" in d else np.nan,
                                center_seg_med_px=d.err_seg_px.median() if "err_seg_px" in d else np.nan, n_images=len(d), n_groups=d.group.nunique()))
            for g, gd in d.groupby("group"):
                oe_unit.append(dict(variant=v, seed=int(s), unit=g, miou_fg=miou_from(gd)[0], pupil_iou=miou_from(gd, [3])[0]))
        if (v, s) in pool_lp:
            d = pd.concat(pool_lp[(v, s)], ignore_index=True)
            e = d.err_reg_px.values
            rec = dict(variant=v, seed=int(s), mean_px=np.mean(e), median_px=np.median(e), p90_px=np.percentile(e, 90),
                       pdr5=(e <= 5).mean(), pdr10=(e <= 10).mean(), pdr15=(e <= 15).mean(), fail20=(e > 20).mean(), n_frames=len(d), n_folds=nf[(v, s)], n_subjects=d.subject.nunique())
            if "err_seg_px" in d:
                es = d.err_seg_px.fillna(1e4).values
                rec.update(seg_median_px=np.median(es), seg_pdr5=(es <= 5).mean())
            if "gate" in d and v.startswith("gate"):
                rec["gate_mean"] = d.gate.mean()
            lp_rows.append(rec)
            for sub, sd in d.groupby("subject"):
                ee = sd.err_reg_px.values
                lp_unit.append(dict(variant=v, seed=int(s), unit=sub, median_px=np.median(ee), mean_px=ee.mean(), pdr5=(ee <= 5).mean()))
            for (sub, vid), sd in d.groupby(["subject", "video"]):
                ee = sd.err_reg_px.values
                lp_vid.append(dict(variant=v, seed=int(s), unit=f"{sub}/{vid}", median_px=np.median(ee), pdr5=(ee <= 5).mean()))
    oe, lp = pd.DataFrame(oe_rows), pd.DataFrame(lp_rows)
    oe.to_csv(R / "openeds_by_seed.csv", index=False); lp.to_csv(R / "lpw_by_seed.csv", index=False)
    # main tables use only (variant, seed) runs that cover every fold
    if len(lp):
        lp = lp[lp.n_subjects == lp.n_subjects.max()]
    if len(oe):
        oe = oe[oe.n_groups == oe.n_groups.max()]
    pd.DataFrame(oe_unit).to_csv(R / "openeds_by_group.csv", index=False)
    pd.DataFrame(lp_unit).to_csv(R / "lpw_by_subject.csv", index=False)
    pd.DataFrame(lp_vid).to_csv(R / "lpw_by_video.csv", index=False)
    order = [v for v in list(VARIANTS) + EXTERNAL if v in set(oe.get("variant", pd.Series()).tolist()) | set(lp.get("variant", pd.Series()).tolist())]
    names = dict(frame="Single frame", mean="Temporal mean", gate="Temporal gate (reference)", gate_cons="Gate + consistency",
                 gate_pseudo="Gate + pseudo-circle LPW", gate_lpw="Gate, LPW only", gate_openeds="Gate, OpenEDS only", gate_human="Gate, human labels only", gate_gap="Gate, pooled-regression center", ritnet="RITnet (seg. only)", ritnet_mt="RITnet + our heads",
                 ritnet_mt_gn="RITnet (GN) + our heads", gate_T3="Gate, T=3", gate_causal="Gate, causal T=5", classic="Classical dark-pupil",
                 pure="PuRe", **{"else": "ElSe"}, excuse="ExCuSe")
    ms = lambda s: f"{s.mean():.3f} $\\pm$ {s.std(ddof=1):.3f}" if len(s) > 1 else f"{s.mean():.3f}"
    ms1 = lambda s: f"{s.mean():.2f} $\\pm$ {s.std(ddof=1):.2f}" if len(s) > 1 else f"{s.mean():.2f}"
    # --- main tables
    if len(oe):
        lines = []
        for v in order:
            g = oe[oe.variant == v]
            if len(g):
                lines.append(f"{names.get(v,v)} & {len(g)} & {ms(g.miou_fg)} & {ms(g.iou_sclera)} & {ms(g.iou_iris)} & {ms(g.iou_pupil)} & {ms(g.dice_pupil)} \\\\")
        (Tb / "tab_openeds.tex").write_text(texminus("\n".join(lines) + "\n"))
    if len(lp):
        lines = []
        for v in order:
            g = lp[lp.variant == v]
            if len(g):
                lines.append(f"{names.get(v,v)} & {len(g)} & {ms1(g.mean_px)} & {ms1(g.median_px)} & {ms(g.pdr5)} & {ms(g.pdr10)} & {ms(g.fail20)} \\\\")
        (Tb / "tab_lpw.tex").write_text(texminus("\n".join(lines) + "\n"))
    # --- paired comparisons vs reference
    ref = args.reference
    comp = []
    fams = [("LPW median error (px), per participant", pd.DataFrame(lp_unit), "median_px", -1),
            ("LPW PDR@5px, per participant", pd.DataFrame(lp_unit), "pdr5", 1),
            ("LPW median error (px), per video", pd.DataFrame(lp_vid), "median_px", -1),
            ("OpenEDS fg-mIoU, per group", pd.DataFrame(oe_unit), "miou_fg", 1)]
    for fam, U, col, better in fams:
        if not len(U) or ref not in set(U.variant):
            continue
        A = U[U.variant == ref].groupby("unit")[col].mean()
        rows = []
        for v in order:
            if v == ref or v not in set(U.variant) or v.startswith("ritnet"):  # RITnet is analysed in its own family
                continue
            Bv = U[U.variant == v].groupby("unit")[col].mean()
            common = A.index.intersection(Bv.index)
            d = (A[common] - Bv[common]).values  # reference minus comparator
            lo, hi = boot_ci(d)
            rows.append(dict(family=fam, comparator=v, n_units=len(common), ref_mean=A[common].mean(), comp_mean=Bv[common].mean(),
                             diff_ref_minus_comp=d.mean(), ci_lo=lo, ci_hi=hi, p_wilcoxon=wilcoxon_p(d), effect_rb=rank_biserial(d),
                             ref_better_units=int(((d * better) > 0).sum())))
        if rows:
            ps = holm([r["p_wilcoxon"] for r in rows])
            for r, p in zip(rows, ps):
                r["p_holm"] = p
            comp += rows
    # architecture family: our single-frame network vs. RITnet variants (same protocol, T=1)
    arch = []
    for fam, U, col, better in fams:
        if not len(U) or "frame" not in set(U.variant):
            continue
        A = U[U.variant == "frame"].groupby("unit")[col].mean()
        rows = []
        for v in ["ritnet_mt", "ritnet_mt_gn", "ritnet"]:
            if v not in set(U.variant):
                continue
            Bv = U[U.variant == v].groupby("unit")[col].mean(); common = A.index.intersection(Bv.index)
            d = (A[common] - Bv[common]).values; lo, hi = boot_ci(d)
            rows.append(dict(family="ARCH " + fam, comparator=v, n_units=len(common), ref_mean=A[common].mean(), comp_mean=Bv[common].mean(),
                             diff_ref_minus_comp=d.mean(), ci_lo=lo, ci_hi=hi, p_wilcoxon=wilcoxon_p(d), effect_rb=rank_biserial(d),
                             ref_better_units=int(((d * better) > 0).sum())))
        for r, p in zip(rows, holm([r["p_wilcoxon"] for r in rows])):
            r["p_holm"] = p
        arch += rows
    pd.DataFrame(arch).to_csv(R / "paired_architecture.csv", index=False)
    if arch:
        A_ = pd.DataFrame(arch); lines = []
        for fam, g in A_.groupby("family", sort=False):
            dd = 2 if "px" in fam else 3
            lines.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{fam[5:]}}}}} \\\\")
            for r in g.itertuples():
                lines.append(f"{names.get(r.comparator, r.comparator)} & {r.n_units} & {fmt(r.ref_mean, dd)} & {fmt(r.comp_mean, dd)} & {fmt(r.diff_ref_minus_comp, dd)} & [{fmt(r.ci_lo, dd)}, {fmt(r.ci_hi, dd)}] & {fmt(r.p_holm, 4)} & {fmt(r.effect_rb, 2)} \\\\")
        (Tb / "tab_arch.tex").write_text(texminus("\n".join(lines) + "\n"))
    C = pd.DataFrame(comp); C.to_csv(R / "paired_comparisons.csv", index=False)
    if len(C):
        lines = []
        for fam, g in C.groupby("family", sort=False):
            lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{fam}}}}} \\\\")
            for r in g.itertuples():
                dd = 2 if "px" in fam else 3
                lines.append(f"\\quad vs.\\ {names.get(r.comparator, r.comparator)} & {r.n_units} & {fmt(r.diff_ref_minus_comp, dd)} & [{fmt(r.ci_lo, dd)}, {fmt(r.ci_hi, dd)}] & {fmt(r.p_wilcoxon, 4)} & {fmt(r.p_holm, 4)} & {fmt(r.effect_rb, 2)} \\\\")
        (Tb / "tab_stats.tex").write_text(texminus("\n".join(lines) + "\n"))
        for k, (fam, g) in enumerate(C.groupby("family", sort=False), start=1):
            dd = 2 if "px" in fam else 3
            rows_ = [f"{names.get(r.comparator, r.comparator)} & {r.n_units} & {fmt(r.ref_mean, dd)} & {fmt(r.comp_mean, dd)} & {fmt(r.diff_ref_minus_comp, dd)} & [{fmt(r.ci_lo, dd)}, {fmt(r.ci_hi, dd)}] & {fmt(r.p_holm, 4)} & {fmt(r.effect_rb, 2)} \\\\" for r in g.itertuples()]
            (Tb / f"tab_stats_f{k}.tex").write_text(texminus("\n".join(rows_) + "\n"))
    # --- seed-level diagnostic: centre from regression vs mask centroid
    if len(lp) and "seg_median_px" in lp:
        lines = []
        for v in order:
            g = lp[lp.variant == v]
            if len(g) and g.seg_median_px.notna().any():
                lines.append(f"{names.get(v,v)} & {ms1(g.median_px)} & {ms(g.pdr5)} & {ms1(g.seg_median_px)} & {ms(g.seg_pdr5)} \\\\")
        (Tb / "tab_heads.tex").write_text(texminus("\n".join(lines) + "\n"))
    # --- deployment & robustness tables
    if (R / "deployment.csv").exists():
        D = pd.read_csv(R / "deployment.csv")
        lines = []
        for r in D.itertuples():
            lines.append(f"{names.get(r.variant, r.variant)} & {r.runtime} & {int(r.T)} & {r.params/1e6:.2f} & {fmt(getattr(r,'median_ms',np.nan),1)} & {fmt(getattr(r,'p95_ms',np.nan),1)} & {fmt(getattr(r,'fps',np.nan),0)} \\\\")
        (Tb / "tab_deploy.tex").write_text(texminus("\n".join(lines) + "\n"))
    if (R / "robustness.csv").exists():
        Rb = pd.read_csv(R / "robustness.csv")
        piv = Rb[Rb.severity.isin([0, 2])].pivot_table(index="kind", columns="variant", values="lpw_median_px")
        lines = []
        for k in ["clean", "dark", "contrast", "blur", "noise", "lowres", "occlusion"]:
            if k in piv.index:
                lines.append(k + " & " + " & ".join(fmt(piv.loc[k].get(v, np.nan), 2) for v in args.robust_variants) + " \\\\")
        (Tb / "tab_robust.tex").write_text(texminus("\n".join(lines) + "\n"))
    # --- macros for the manuscript text
    mac = {}
    def put(k, v): mac[k] = v
    sp = json.loads((w / "splits/split_report.json").read_text()) if (w / "splits/split_report.json").exists() else {}
    if "openeds" in sp:
        o = sp["openeds"]
        put("OEseq", str(o["sequences"])); put("OEgroups", str(o["groups"]))
        for k in ["train", "val", "test"]:
            put(f"OEframes{k.title()}", f"{o['frames_per_split'].get(k,0):,}"); put(f"OEhuman{k.title()}", f"{o['human_labelled_per_split'].get(k,0):,}")
            put(f"OEseq{k.title()}", str(o["sequences_per_split"].get(k, 0))); put(f"OEgroups{k.title()}", str(o["groups_per_split"].get(k, 0)))
    if "lpw" in sp:
        put("LPWtestN", str(len(sp["lpw"]["test_subjects"]))); put("LPWvalN", str(len(sp["lpw"]["val_subjects"]))); put("LPWtrainN", str(len(sp["lpw"]["train_subjects"])))
        put("LPWtestFrames", f"{int(sp['lpw']['valid_frames'].get('test',0)):,}")
    for v in order:
        key = re.sub(r"[^A-Za-z]", "", v.title())
        g = oe[oe.variant == v] if len(oe) else pd.DataFrame()
        if len(g):
            put(f"OE{key}mIoU", f"{g.miou_fg.mean():.3f}"); put(f"OE{key}Pupil", f"{g.iou_pupil.mean():.3f}")
        g = lp[lp.variant == v] if len(lp) else pd.DataFrame()
        if len(g):
            put(f"LP{key}Med", f"{g.median_px.mean():.2f}"); put(f"LP{key}PDRfive", f"{g.pdr5.mean():.3f}"); put(f"LP{key}Mean", f"{g.mean_px.mean():.2f}")
    for r in C.itertuples() if len(C) else []:
        if r.family.startswith("LPW median error (px), per participant"):
            key = re.sub(r"[^A-Za-z]", "", r.comparator.title())
            put(f"Diff{key}", f"{r.diff_ref_minus_comp:.2f}"); put(f"CI{key}", f"[{r.ci_lo:.2f}, {r.ci_hi:.2f}]"); put(f"P{key}", f"{r.p_holm:.3f}")
    nseeds = int(lp.groupby("variant").seed.nunique().max()) if len(lp) else 0
    put("Nseeds", str(nseeds))
    (Tb / "results_macros.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{texminus(v)}}}\n" for k, v in mac.items()))
    log(f"stats written: {len(oe)} OpenEDS runs, {len(lp)} LPW runs, {len(C)} paired comparisons")

# ----------------------------------------------------------------------------- plots

def cmd_plots(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w = wpaths(args); Fg = w / "figures"; R = w / "results"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "font.family": "DejaVu Sans"})
    pal = {"frame": "#7f7f7f", "mean": "#9ecae1", "gate": "#08519c", "gate_cons": "#6a51a3", "gate_pseudo": "#d94801",
           "gate_lpw": "#41ab5d", "gate_human": "#fd8d3c", "gate_gap": "#969696", "ritnet": "#8c510a", "ritnet_mt": "#bf812d", "gate_openeds": "#bcbddc", "gate_T3": "#4292c6", "gate_causal": "#2171b5", "classic": "#000000",
           "ritnet_mt_gn": "#dfc27d", "pure": "#e7298a", "else": "#66a61e", "excuse": "#a6761d"}
    names = dict(frame="Single frame", mean="Temporal mean", gate="Temporal gate", gate_cons="Gate + consistency", gate_pseudo="Gate + pseudo-circle",
                 gate_lpw="Gate, LPW only", gate_openeds="Gate, OpenEDS only", gate_human="Gate, human labels only", gate_gap="Gate, pooled-regression center", ritnet="RITnet (segmentation only)", ritnet_mt="RITnet backbone + our heads", ritnet_mt_gn="RITnet (GN) backbone + our heads", gate_T3="Gate, T=3", gate_causal="Gate, causal", classic="Classical",
                 pure="PuRe", excuse="ExCuSe", **{"else": "ElSe"})
    order = list(VARIANTS) + EXTERNAL

    def save(fig, n):
        fig.savefig(Fg / f"{n}.pdf", bbox_inches="tight"); fig.savefig(Fg / f"{n}.png", bbox_inches="tight"); plt.close(fig)
    # 1 PDR curves (seed-pooled)
    runs = {}
    tmp = {}
    for rd in sorted((w / "runs").glob("fold*/*_s*")):
        if (rd / "test_lpw.csv").exists():
            v, sd = rd.name.rsplit("_s", 1)
            tmp.setdefault((v, sd), []).append(pd.read_csv(rd / "test_lpw.csv", dtype={"subject": str, "video": str}))
    for (v, sd), L in tmp.items():
        runs.setdefault(v, []).append(pd.concat(L, ignore_index=True))
    if runs:
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.6))
        th = np.linspace(0, 20, 101)
        for v in [o for o in order if o in runs]:
            curves = np.stack([[(d.err_reg_px.values <= t).mean() for t in th] for d in runs[v]])
            ax[0].plot(th, curves.mean(0), color=pal.get(v), lw=2 if v == "gate" else 1.2, label=names.get(v, v))
            if len(curves) > 1:
                ax[0].fill_between(th, curves.min(0), curves.max(0), color=pal.get(v), alpha=0.15, lw=0)
        ax[0].axvline(5, ls=":", c="k", lw=0.8); ax[0].set_xlabel("Error threshold (px, original resolution)"); ax[0].set_ylabel("Detection rate")
        ax[0].set_title("a) LPW pupil-center detection rate", loc="left", fontsize=9); ax[0].set_xlim(0, 20); ax[0].set_ylim(0, 1)
        fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
        U = pd.read_csv(R / "lpw_by_subject.csv", dtype={"unit": str}) if (R / "lpw_by_subject.csv").exists() else None
        if U is not None and len(U):
            vs = [o for o in order if o in set(U.variant)]
            M = U.groupby(["variant", "unit"]).median_px.mean().unstack(0)
            for j, v in enumerate(vs):
                ax[1].scatter(np.full(len(M), j) + np.random.default_rng(j).uniform(-.12, .12, len(M)), M[v], s=14, color=pal.get(v), zorder=3)
                ax[1].hlines(M[v].median(), j - .3, j + .3, color="k", lw=1.5)
            if "gate" in vs:
                for u in M.index:
                    ax[1].plot(range(len(vs)), M.loc[u, vs], color="0.8", lw=0.6, zorder=1)
            ax[1].set_xticks(range(len(vs))); ax[1].set_xticklabels([names.get(v, v) for v in vs], rotation=55, ha="right", fontsize=6)
            ax[1].set_ylabel("Median error (px)"); ax[1].set_yscale("log")
            ax[1].set_title("b) Unseen participants (lines link the same person)", loc="left", fontsize=9)
        fig.tight_layout(rect=(0, 0.13, 1, 1)); save(fig, "fig_lpw_pdr")
    # 2 forest plot
    if (R / "paired_comparisons.csv").exists():
        C = pd.read_csv(R / "paired_comparisons.csv")
        fams = [f for f in C.family.unique() if "per participant" in f and "median" in f or "OpenEDS" in f]
        if fams:
            fig, axs = plt.subplots(1, len(fams), figsize=(3.6 * len(fams), 2.6), squeeze=False)
            for ax, fam in zip(axs[0], fams):
                g = C[C.family == fam].reset_index(drop=True)
                lim = 5.0 if "px" in fam else 0.1   # very large differences are reported in the table, not drawn
                g = g[g.diff_ref_minus_comp.abs() <= lim].reset_index(drop=True)
                y = np.arange(len(g))[::-1]
                ax.errorbar(g.diff_ref_minus_comp, y, xerr=[g.diff_ref_minus_comp - g.ci_lo, g.ci_hi - g.diff_ref_minus_comp], fmt="o", color="#08519c", ms=4, capsize=2)
                ax.axvline(0, c="k", lw=0.8)
                ax.set_yticks(y); ax.set_yticklabels([names.get(c, c) for c in g.comparator], fontsize=7)
                for yy, r in zip(y, g.itertuples()):
                    ax.text(1.02, yy, f"p$_{{Holm}}$={r.p_holm:.3f}", transform=ax.get_yaxis_transform(), fontsize=6.5, va="center")
                ax.set_xlabel("Gate minus comparator" + (" (px; <0 favors gate)" if "px" in fam else " (>0 favors gate)"), fontsize=7.5)
                ax.set_title(fam, fontsize=8, loc="left")
            fig.tight_layout(); save(fig, "fig_forest")
    # 3 OpenEDS per-class IoU
    if (R / "openeds_by_seed.csv").exists():
        O = pd.read_csv(R / "openeds_by_seed.csv")
        if len(O):
            vs = [o for o in order if o in set(O.variant) and O[O.variant == o].miou_fg.mean() > 0.5] or [o for o in order if o in set(O.variant)]
            fig, ax = plt.subplots(figsize=(7.2, 3.0))
            cols = ["iou_sclera", "iou_iris", "iou_pupil", "miou_fg"]; lab = ["Sclera", "Iris", "Pupil", "Mean (fg)"]
            wd = 0.8 / len(vs)
            for j, v in enumerate(vs):
                g = O[O.variant == v]
                ax.bar(np.arange(4) + j * wd, g[cols].mean(), wd, yerr=g[cols].std(ddof=1).fillna(0) if len(g) > 1 else None, color=pal.get(v), label=names.get(v, v), capsize=1.5)
            OO = O[O.variant.isin(vs)]
            ax.set_ylim(OO[cols].min().min() - 0.01, OO[cols].max().max() + 0.006); ax.set_xticks(np.arange(4) + 0.4 - wd / 2); ax.set_xticklabels(lab); ax.set_ylabel("IoU vs. human masks")
            fig.legend(*ax.get_legend_handles_labels(), fontsize=6.5, ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.01))
            fig.tight_layout(rect=(0, 0.12, 1, 1)); save(fig, "fig_openeds_iou")
    # 4 robustness
    if (R / "robustness.csv").exists():
        Rb = pd.read_csv(R / "robustness.csv")
        kinds = ["dark", "contrast", "blur", "noise", "lowres", "occlusion"]
        fig, axs = plt.subplots(1, 6, figsize=(7.4, 2.0), sharey=True)
        for ax, k in zip(axs, kinds):
            for v in Rb.variant.unique():
                g = Rb[(Rb.variant == v) & (Rb.kind.isin([k, "clean"]))].sort_values("severity")
                ax.plot(g.severity, g.lpw_median_px, "-o", ms=3, color=pal.get(v), label=names.get(v, v))
            ax.set_title(k, fontsize=8); ax.set_xticks([0, 1, 2, 3])
        axs[0].set_ylabel("LPW median error (px)")
        fig.legend(*axs[0].get_legend_handles_labels(), fontsize=6.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.08))
        fig.supxlabel("Severity (0 = clean)", fontsize=8); fig.tight_layout(); save(fig, "fig_robustness")
    # 5 qualitative montage
    st = Store(w, args.fold)
    ex = sorted((w / "runs").glob(f"fold{args.fold}/gate_s{args.example_seed}/examples_openeds.npz"))
    if ex and st.oe_meta is not None:
        z = np.load(ex[0])
        cmap = np.array([[0, 0, 0], [70, 180, 90], [60, 120, 230], [240, 200, 40]], np.uint8)
        D = pd.read_csv(w / "runs" / f"fold{args.fold}" / f"gate_s{args.example_seed}" / "test_openeds.csv")
        D["iou"] = [(r.tp3 / max(r.tp3 + r.fp3 + r.fn3, 1)) for r in D.itertuples()]
        D = D[(D.tp3 + D.fn3) > 0]  # frames whose reference contains a pupil
        sel = D[D.i.isin(z["idx"])].sort_values("iou")
        pick = list(sel.i.values[[0, 1, len(sel) // 2, -2, -1]]) if len(sel) >= 5 else list(sel.i.values)
        fig, axs = plt.subplots(3, len(pick), figsize=(7.2, 4.0))
        axs = np.atleast_2d(axs)
        for j, i in enumerate(pick):
            k = list(z["idx"]).index(i)
            img = st.oe_X[i]; gt = st.oe_H[i]; pr = z["pred"][k]
            for r_, a in enumerate([img, cmap[gt], cmap[pr]]):
                axs[r_, j].imshow(a, cmap="gray" if r_ == 0 else None); axs[r_, j].axis("off")
            axs[0, j].set_title(f"pupil IoU {sel[sel.i == i].iou.values[0]:.2f}", fontsize=7)
        for r_, t in enumerate(["Input", "Reference", "Prediction"]):
            axs[r_, 0].text(-0.08, 0.5, t, transform=axs[r_, 0].transAxes, rotation=90, va="center", ha="right", fontsize=8)
        fig.tight_layout(); save(fig, "fig_qualitative")
    if runs and "gate" in runs and st.lp_meta is not None:
        d = runs["gate"][0].sort_values("err_reg_px")
        pick = d.iloc[np.linspace(0, len(d) - 1, 6).astype(int)]
        fig, axs = plt.subplots(1, 6, figsize=(7.2, 1.6))
        for ax, r in zip(axs, pick.itertuples()):
            m = st.lp_meta.iloc[r.i]
            ax.imshow(st.lp_X[r.i], cmap="gray"); S = st.lp_X.shape[1]
            ax.plot(m.cx / m.W0 * S, m.cy / m.H0 * S, "+", c="#2ca02c", ms=8, mew=1.5)
            ax.plot(r.px / m.W0 * S, r.py / m.H0 * S, "x", c="#d62728", ms=6, mew=1.5)
            ax.set_title(f"{r.err_reg_px:.1f} px", fontsize=7); ax.axis("off")
        fig.tight_layout(); save(fig, "fig_lpw_examples")
    # 6 training curves
    hs = sorted((w / "runs").glob(f"fold{args.fold}/*_s{args.example_seed}/history.csv"))
    if hs:
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
        for h in hs:
            v = h.parent.name.rsplit("_s", 1)[0]; H = pd.read_csv(h)
            if "val_oe_miou" in H: ax[0].plot(H.step, H.val_oe_miou, color=pal.get(v), label=names.get(v, v))
            if "val_lp_median_px" in H: ax[1].plot(H.step, H.val_lp_median_px, color=pal.get(v))
        ax[0].set_ylabel("Validation OpenEDS fg-mIoU"); ax[1].set_ylabel("Validation LPW median error (px)"); ax[1].set_yscale("log")
        for a in ax: a.set_xlabel("Training step")
        ax[0].legend(fontsize=6, frameon=False); fig.tight_layout(); save(fig, "fig_training")
    # 7 gate distribution
    gd = [pd.read_csv(p) for p in (w / "runs").glob("fold*/gate_s*/test_lpw.csv")]
    if gd:
        fig, ax = plt.subplots(figsize=(3.4, 2.3))
        g = pd.concat(gd)
        ax.hist(g.gate, bins=40, color="#08519c"); ax.set_xlabel("Mean gate value $\\bar G$ (1 = central frame)"); ax.set_ylabel("Frames")
        fig.tight_layout(); save(fig, "fig_gate")
    # 8 accuracy vs latency
    if (R / "deployment.csv").exists() and (R / "lpw_by_seed.csv").exists():
        D = pd.read_csv(R / "deployment.csv"); L = pd.read_csv(R / "lpw_by_seed.csv")
        D = D[D.runtime == "ONNX-CPU"] if "ONNX-CPU" in set(D.runtime) else D
        fig, ax = plt.subplots(figsize=(3.4, 2.4))
        for r in D.itertuples():
            m = L[L.variant == r.variant].median_px.mean()
            if np.isfinite(getattr(r, "median_ms", np.nan)):
                ax.scatter(r.median_ms, m, color=pal.get(r.variant), s=30); ax.annotate(names.get(r.variant, r.variant), (r.median_ms, m), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("Latency per clip, ONNX CPU (ms)"); ax.set_ylabel("LPW median error (px)")
        fig.tight_layout(); save(fig, "fig_latency")
    log("figures written to " + str(Fg))

# ----------------------------------------------------------------------------- timing

def cmd_timing(args):
    w = wpaths(args); dev = get_device(args.device)
    res = {}
    for v in ["frame", "gate"]:
        cfg = VARIANTS[v]; T = cfg[1]
        m = build_model(cfg, args.base).to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-4)
        x = torch.randn(args.batch, T, 1, args.img_size, args.img_size, device=dev)
        ts = []
        for k in range(8):
            t = time.perf_counter()
            lg, g, _ = m(x); (lg.mean() + g.mean()).backward(); opt.step(); opt.zero_grad()
            if dev.type == "mps": torch.mps.synchronize()
            ts.append(time.perf_counter() - t)
        res[v] = float(np.median(ts[2:]))
    est = {k: v * args.steps / 3600 for k, v in res.items()}
    log(f"device {dev}: s/step {res}; hours per run at {args.steps} steps: {est}")
    (w / "logs/timing.json").write_text(json.dumps(dict(device=str(dev), sec_per_step=res, hours_per_run=est), indent=2))

# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["inventory", "splits", "cache", "timing", "train", "eval", "classic", "robust", "deploy", "stats", "plots"])
    p.add_argument("--data_root", default="~/Downloads/NeuroSight/datasets")
    p.add_argument("--work", default="~/Downloads/NeuroSight/benchmark_v12")
    p.add_argument("--variant", default="gate", choices=list(VARIANTS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--img_size", type=int, default=192)
    p.add_argument("--base", type=int, default=32)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lam_c", type=float, default=2.0)
    p.add_argument("--lam_e", type=float, default=1.0)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--patience", type=int, default=0)
    p.add_argument("--val_max", type=int, default=1500)
    p.add_argument("--eval_bs", type=int, default=16)
    p.add_argument("--test_stride", type=int, default=1)
    p.add_argument("--netres", action="store_true", help="evaluate OpenEDS at network resolution (faster, not for final tables)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--openeds_block", type=int, default=100)
    p.add_argument("--lpw_test_n", type=int, default=6)
    p.add_argument("--lpw_val_n", type=int, default=2)
    p.add_argument("--lpw_test_subjects", default="")
    p.add_argument("--reference", default="gate")
    p.add_argument("--example_seed", type=int, default=0)
    p.add_argument("--classic_deltas", type=float, nargs="+", default=[10, 15, 20, 25, 30, 40])
    p.add_argument("--robust_variants", nargs="+", default=["frame", "mean", "gate"])
    p.add_argument("--robust_stride", type=int, default=20)
    p.add_argument("--deploy_variants", nargs="+", default=["frame", "gate"])
    p.add_argument("--lat_iters", type=int, default=100)
    p.add_argument("--seq_merge_corr", type=float, default=0.98)
    p.add_argument("--nfolds", type=int, default=4)
    p.add_argument("--fold", type=int, default=0)
    args = p.parse_args()
    global DATA_ROOT
    DATA_ROOT = Path(args.data_root).expanduser().resolve()
    if os.environ.get("NS_THREADS"):
        torch.set_num_threads(int(os.environ["NS_THREADS"]))
    globals()["cmd_" + args.cmd](args)


if __name__ == "__main__":
    main()
