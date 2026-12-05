#!/usr/bin/env python3
"""Re-evaluate PuRe using square, aspect-preserving and causal crop sampling on frozen LPW test frames."""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ns_pupilext import make, read_pupil


MODES = ("square192", "aspect224x168", "causal_crop192")


def region(gray, mode, prior):
    height, width = gray.shape
    if mode == "aspect224x168":
        return 0, 0, width, height, 224, 168
    if mode == "causal_crop192" and prior is not None:
        edge = min(288, height, width)
        x = int(np.clip(round(prior[0] - (edge - 1) / 2), 0, width - edge))
        y = int(np.clip(round(prior[1] - (edge - 1) / 2), 0, height - edge))
        return x, y, edge, edge, 192, 192
    return 0, 0, width, height, 192, 192


def detect(detector, gray, rectangle):
    left, top, width, height, out_width, out_height = rectangle
    sampled = cv2.resize(gray[top:top + height, left:left + width],
                         (out_width, out_height), interpolation=cv2.INTER_AREA)
    cx, cy, confidence = read_pupil(detector.run(sampled))
    if not (0 <= cx < out_width and 0 <= cy < out_height):
        return math.nan, math.nan, confidence
    # Invert the pixel-centre mapping used by OpenCV resizing.
    x = left + (cx + 0.5) * width / out_width - 0.5
    y = top + (cy + 0.5) * height / out_height - 0.5
    return x, y, confidence


def run_video(job):
    path, rows, modes, smoke_native = job
    cv2.setNumThreads(1)
    detectors = {mode: make("pure") for mode in modes}
    native = make("pure") if smoke_native else None
    requests = {row.frame: row for row in rows.itertuples(index=False)}
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise OSError(f"Cannot open {path}")

    result = []
    prior = None
    try:
        for frame in range(max(requests) + 1):
            ok, source = cap.read()
            if not ok:
                raise OSError(f"Decoding ended at frame {frame} in {path}")
            row = requests.get(frame)
            if row is None:
                prior = None
                continue
            gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY) if source.ndim == 3 else source
            for mode, detector in detectors.items():
                rectangle = region(gray, mode, prior)
                x, y, confidence = detect(detector, gray, rectangle)
                found = math.isfinite(x) and math.isfinite(y)
                used_crop = mode == "causal_crop192" and prior is not None
                if mode == "causal_crop192":
                    prior = (x, y) if found else None
                error = math.hypot(x - row.cx, y - row.cy) if found else math.nan
                result.append((row.idx, row.subject, row.video, frame, mode, x, y,
                               confidence, found, error, used_crop))
            if native is not None:
                x, y, confidence = read_pupil(native.run(gray))
                found = math.isfinite(x) and math.isfinite(y)
                result.append((row.idx, row.subject, row.video, frame, "native_smoke", x, y,
                               confidence, found, math.hypot(x-row.cx, y-row.cy) if found else math.nan, False))
    finally:
        cap.release()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    rows = pd.read_csv(args.work / "cache/lpw_meta.csv", dtype={"subject": str, "video": str})
    rows = rows.loc[rows.valid == 1, ["idx", "subject", "video", "frame", "cx", "cy"]]
    videos = pd.read_csv(args.work / "splits/lpw_split.csv", dtype={"subject": str, "video": str})
    paths = videos.set_index(["subject", "video"]).video_path
    groups = list(rows.groupby(["subject", "video"], sort=False))
    if args.smoke:
        groups = [(key, group.head(48)) for key, group in groups[:2]]

    cols = ["i", "subject", "video", "frame", "mode", "x", "y", "confidence",
            "detected", "error_px", "used_crop"]
    jobs = [(str(args.data_root / paths.loc[key]), group, MODES, args.smoke) for key, group in groups]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = []
        for num, values in enumerate(pool.map(run_video, jobs), 1):
            results.extend(values)
            if num % 6 == 0 or num == len(jobs):
                print(f"{num}/{len(jobs)} videos processed", flush=True)

    result = pd.DataFrame.from_records(results, columns=cols)
    expected = sum(len(group) for _, group in groups)
    mode_counts = result.groupby("mode").i.nunique()
    if not (mode_counts == expected).all() or result.duplicated(["i", "mode"]).any():
        raise RuntimeError("LPW prediction identity or coverage mismatch")
    args.output.mkdir(parents=True, exist_ok=True)
    result.sort_values(["mode", "i"]).to_csv(args.output / "pure_sampling_predictions.csv.gz", index=False,
                                             compression={"method": "gzip", "mtime": 0})
    output = {"videos": len(groups), "frames_per_mode": expected, "workers": args.workers,
              "smoke": args.smoke, "seconds_all_modes_including_decoding": time.perf_counter() - t0}
    (args.output / "pure_sampling_run.json").write_text(json.dumps(output, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
