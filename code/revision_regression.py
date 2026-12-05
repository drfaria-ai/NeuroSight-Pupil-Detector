#!/usr/bin/env python3
"""Compare global and spatially pooled coordinate probes on the same frozen encoder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

import ns_bench as bench


ALPHAS = (.1, 1., 10., 100., 1000.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    m = pd.read_csv(args.cache / "clip_manifest.csv", dtype={"subject": str, "video": str})
    clips = np.load(args.cache / "lpw_sample.npy", mmap_mode="r")
    folds = json.loads((args.work / "splits/folds.json").read_text())["lpw"]
    scale = m[["W0", "H0"]].to_numpy()
    y = m[["cx", "cy"]].to_numpy() / scale
    predictions = []
    for fold, partition in folds.items():
        roles = m.subject.map(partition).to_numpy()
        train, valid, test = (roles == x for x in ("train", "val", "test"))
        model, _ = bench.load_model(args.work / "runs" / f"fold{fold}" / "frame_s0/best.pt", torch.device("cpu"))
        features = {1: [], 4: []}
        with torch.inference_mode():
            for start in range(0, len(m), 12):
                x = np.ascontiguousarray(clips[start:start+12, 4, None], dtype=np.float32) / 127.5 - 1.0
                z = model.enc(torch.from_numpy(x))[3]
                for grid in features:
                    features[grid].append(F.adaptive_avg_pool2d(z, grid).flatten(1).cpu().numpy())
        for grid, blocks in features.items():
            feature = np.concatenate(blocks)
            results = []
            for alpha in ALPHAS:
                regressor = make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="lsqr", tol=1e-5))
                regressor.fit(feature[train], y[train])
                delta = (regressor.predict(feature[valid]) - y[valid]) * scale[valid]
                results.append((np.median(np.linalg.norm(delta, axis=1)), alpha, regressor))
            val_error, alpha, model_val = min(results, key=lambda t: (t[0], t[1]))
            predicted = model_val.predict(feature[test]).clip(0, 1) * scale[test]
            test_meta = m.loc[test, ["idx", "subject", "video", "frame"]].copy()
            test_meta[["pred_x", "pred_y"]] = predicted
            test_meta["error_px"] = np.linalg.norm(predicted - y[test]*scale[test], axis=1)
            test_meta = test_meta.assign(fold=int(fold), grid=grid, alpha=alpha, val_median_px=val_error,
                                         n_train=int(train.sum()), n_val=int(valid.sum()))
            predictions.append(test_meta)
            print(f"fold {fold}, {grid}x{grid}: validation median={val_error:.2f}px, alpha={alpha}", flush=True)

    d = pd.concat(predictions, ignore_index=True)
    if d.duplicated(["grid", "idx"]).any() or d.groupby("grid").size().ne(len(m)).any():
        raise RuntimeError("Each grid must make exactly one held-out prediction per sampled frame")
    args.output.mkdir(parents=True, exist_ok=True)
    d.to_csv(args.output / "regression_probe_predictions.csv.gz", index=False,
             compression={"method": "gzip", "mtime": 0})
    summary = d.assign(within5=d.error_px.le(5)).groupby("grid").agg(
        test_frames=("idx", "size"), median_px=("error_px", "median"), pdr5=("within5", "mean"))
    summary.to_csv(args.output / "regression_probe_summary.csv")


if __name__ == "__main__":
    main()
