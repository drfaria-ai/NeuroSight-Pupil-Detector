#!/usr/bin/env python3
"""Frozen-checkpoint LPW sampling, selective evaluation and time-stride diagnostics."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


OFFSETS = np.array([-8, -4, -2, -1, 0, 1, 2, 4, 8])
CORRUPTIONS = ("dark", "contrast", "blur", "noise", "lowres", "occlusion")
K = 192


def sample_video(job):
    path, rows = job
    cv2.setNumThreads(1)
    targets = rows.frame.to_numpy()
    last = int((rows.vend - rows.vstart).iloc[0])
    requests = np.clip(targets[:, None] + OFFSETS, 0, last)
    wanted = set(requests.ravel())
    images = {}
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise OSError(f"Cannot open {path}")
    try:
        for frame in range(max(wanted) + 1):
            ok, source = cap.read()
            if not ok:
                raise OSError(f"Decoding ended at frame {frame} in {path}")
            if frame in wanted:
                gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY) if source.ndim == 3 else source
                images[frame] = cv2.resize(gray, (K, K), interpolation=cv2.INTER_AREA)
    finally:
        cap.release()
    return np.stack([[images[f] for f in clip] for clip in requests])


def prepare(args, output):
    meta = pd.read_csv(args.work / "cache/lpw_meta.csv", dtype={"subject": str, "video": str})
    paths = pd.read_csv(args.work / "splits/lpw_split.csv", dtype={"subject": str, "video": str})
    paths = paths.set_index(["subject", "video"]).video_path
    groups = []
    jobs = []
    for num, (key, group) in enumerate(meta.groupby(["subject", "video"], sort=False)):
        if args.smoke and num >= 6:
            break
        phase = (37 * num + 13) % args.stride
        targets = group[(group.valid == 1) & (group.frame % args.stride == phase)]
        if args.smoke:
            targets = targets.head(2)
        groups.append(targets)
        jobs.append((str(args.data_root / paths.loc[key]), targets))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        clips = np.concatenate(list(pool.map(sample_video, jobs)))
    meta = pd.concat(groups, ignore_index=True)[["idx", "subject", "video", "frame", "cx", "cy", "W0", "H0"]]
    if len(meta) != len(clips) or meta.idx.duplicated().any():
        raise RuntimeError("Sample and frame metadata disagree")
    meta.to_csv(output / "clip_manifest.csv", index=False)
    np.save(output / "lpw_sample.npy", clips)
    print(f"Prepared {len(meta)} centres across {len(groups)} videos", flush=True)


def inference(args, cache):
    import ns_bench as bench
    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    device = torch.device(args.device)
    folds = json.loads((args.work / "splits/folds.json").read_text())["lpw"]
    meta = pd.read_csv(cache / "clip_manifest.csv", dtype={"subject": str, "video": str})
    images = np.load(cache / "lpw_sample.npy", mmap_mode="r")
    output = []
    for fold, split in folds.items():
        part = meta[meta.subject.map(split).eq("test")].copy()
        if not len(part):
            continue
        for name in ("frame", "mean", "gate", "gate_gap"):
            model, saved = bench.load_model(args.work / "runs" / f"fold{fold}" / f"{name}_s0/best.pt", device)
            t = saved["cfg"][1]
            conditions = ["clean"]
            if name != "gate_gap":
                conditions.extend(CORRUPTIONS)
            if name in ("mean", "gate"):
                conditions.extend(["stride2", "stride4"])
            if args.smoke:
                conditions = [condition for condition in conditions if condition in ("clean", "noise", "stride2")]
            for condition in conditions:
                stride = {"stride2": 2, "stride4": 4}.get(condition, 1)
                requested = np.arange(-t // 2 + 1, t // 2 + 1) * stride
                columns = np.searchsorted(OFFSETS, requested)
                if not np.array_equal(OFFSETS[columns], requested):
                    raise RuntimeError("Clip support is incomplete")
                for start in range(0, len(part), args.batch):
                    m = part.iloc[start:start + args.batch].copy()
                    x = images[m.index.to_numpy()[:, None], columns[None, :]][:, :, None]
                    if condition in CORRUPTIONS:
                        x = bench.corrupt(condition, 2, x, seed=101000 + int(fold) * 1000 + start)
                    with torch.inference_mode():
                        logits, geo, gate = model(bench.to_t(x, device))
                        mask_center = bench.hard_centroid(logits).cpu().numpy()
                        coords = geo[:, :2].cpu().numpy()
                        gate = gate.cpu().numpy()
                    shape = m[["W0", "H0"]].to_numpy()
                    predicted = coords * shape
                    centroids = mask_center * shape
                    m[["pred_x", "pred_y"]] = predicted
                    m[["mask_x", "mask_y"]] = centroids
                    m["head_error_px"] = np.linalg.norm(predicted - m[["cx", "cy"]].to_numpy(), axis=1)
                    m["disagreement_px"] = np.linalg.norm(predicted - centroids, axis=1)
                    m["gate_mean"] = gate
                    m["fold"] = int(fold)
                    m["variant"] = name
                    m["condition"] = condition
                    output.append(m.drop(columns=["cx", "cy", "W0", "H0"]))
                print(f"fold {fold}, {name}, {condition}, {len(part)} frames", flush=True)

    result = pd.concat(output, ignore_index=True)
    if result.duplicated(["idx", "variant", "condition"]).any():
        raise RuntimeError("Non-unique held-out frame results")
    args.output.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output / "inference_predictions.csv.gz", index=False,
                  compression={"method": "gzip", "mtime": 0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "evaluate"])
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--stride", type=int, default=160)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.mode == "prepare":
        if args.data_root is None:
            parser.error("prepare requires --data-root")
        prepare(args, args.cache)
    else:
        if args.output is None:
            parser.error("evaluate requires --output")
        inference(args, args.cache)


if __name__ == "__main__":
    main()
