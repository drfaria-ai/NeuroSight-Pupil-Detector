#!/usr/bin/env python3
"""
Published classical pupil detectors (PuRe, ElSe, ExCuSe; implementations from PyPupilEXT / EyeRecToo)
on every LPW frame at native 640x480 resolution, scored exactly like ns_bench.py's classical baseline.

No training and no tuning: default parameters. Every LPW participant belongs to exactly one test fold,
so each video is processed once and its frames are written to the fold in which that participant is tested:
  work/runs/fold{k}/{pure,else,excuse}_s0/test_lpw.csv   (i, subject, video, frame, px, py, err_reg_px, conf, detected)
Undetected frames get err_reg_px = 1e4 (same convention as the classical baseline); ns_extra.py classic_summary
also reports results without that penalty.

Runs in a separate Python 3.10 environment with the PyPupilEXT wheel (see setup_pupilext.sh). No torch needed.
  python ns_pupilext.py --data_root ~/Downloads/NeuroSight/legacy_original --work ~/Downloads/NeuroSight/benchmark_v12/work --workers 10
"""
from __future__ import annotations

import argparse, json, os, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

ALGS = ["pure", "else", "excuse"]


def make(alg):
    import pypupilext as pp
    return {"pure": pp.PuRe, "else": pp.ElSe, "excuse": pp.ExCuSe}[alg]()


def read_pupil(p):
    try:
        c = p.center
        cx, cy = (float(c[0]), float(c[1])) if not hasattr(c, "x") else (float(c.x), float(c.y))
    except Exception:
        return np.nan, np.nan, np.nan
    try:
        size_ok = p.majorAxis() > 0
    except Exception:
        try:
            size_ok = p.diameter() > 0
        except Exception:
            size_ok = True
    conf = float(getattr(p, "confidence", np.nan))
    if not size_ok or cx <= 0 or cy <= 0:
        return np.nan, np.nan, conf
    return cx, cy, conf


def work_video(job):
    video_path, rows, algs = job
    dets = {a: make(a) for a in algs}
    want = {int(r["frame"]): r for r in rows}
    out = {a: [] for a in algs}
    cap = cv2.VideoCapture(video_path)
    last = max(want)
    t0 = time.time()
    for f in range(last + 1):
        ok, fr = cap.read()
        if not ok:
            break
        if f not in want:
            continue
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
        r = want[f]
        for a, d in dets.items():
            cx, cy, conf = read_pupil(d.run(g))
            det = bool(np.isfinite(cx))
            out[a].append(dict(i=int(r["idx"]), subject=str(r["subject"]), video=str(r["video"]), frame=f, px=cx, py=cy,
                               err_reg_px=float(np.hypot(cx - r["cx"], cy - r["cy"])) if det else 1e4, conf=conf, detected=int(det)))
    cap.release()
    return out, len(want), time.time() - t0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="~/Downloads/NeuroSight/legacy_original")
    p.add_argument("--work", default="~/Downloads/NeuroSight/benchmark_v12/work")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    p.add_argument("--algs", nargs="+", default=ALGS)
    p.add_argument("--limit_videos", type=int, default=0, help="smoke test: only the first N videos")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    root = Path(a.data_root).expanduser().resolve(); w = Path(a.work).expanduser().resolve()
    import pypupilext  # fail early with a clear message if the wheel is missing  # noqa: F401
    meta = pd.read_csv(w / "cache/lpw_meta.csv", dtype={"subject": str, "video": str})
    vids = pd.read_csv(w / "splits/lpw_split.csv", dtype={"subject": str, "video": str}).set_index(["subject", "video"]).video_path
    folds = json.loads((w / "splits/folds.json").read_text())["lpw"]
    test_fold = {s: int(k) for k, m in folds.items() for s, sp in m.items() if sp == "test"}
    algs = [x for x in a.algs if a.overwrite or not all((w / "runs" / f"fold{k}" / f"{x}_s0" / "test_lpw.csv").exists() for k in set(test_fold.values()))]
    if not algs:
        print("all detector results exist (use --overwrite to recompute)"); return
    meta = meta[meta.valid == 1]
    jobs = [(str(root / vids.loc[key]), g[["idx", "subject", "video", "frame", "cx", "cy"]].to_dict("records"), algs)
            for key, g in meta.groupby(["subject", "video"], sort=False)]
    if a.limit_videos:
        jobs = jobs[:a.limit_videos]
    print(time.strftime("[%H:%M:%S]"), f"{len(jobs)} videos, {sum(len(j[1]) for j in jobs)} frames, detectors {algs}, {a.workers} workers", flush=True)
    res = {x: [] for x in algs}
    t0 = time.time(); done = 0
    with Pool(a.workers) as pool:
        for out, n, sec in pool.imap_unordered(work_video, jobs):
            done += 1
            for x in algs:
                res[x] += out[x]
            print(time.strftime("[%H:%M:%S]"), f"video {done}/{len(jobs)}: {n} frames in {sec:.0f}s", flush=True)
    for x in algs:
        d = pd.DataFrame(res[x])
        d["fold"] = d.subject.map(test_fold)
        for k, g in d.groupby("fold"):
            rd = w / "runs" / f"fold{int(k)}" / f"{x}_s0"
            rd.mkdir(parents=True, exist_ok=True)
            g.drop(columns="fold").sort_values("i").to_csv(rd / ("test_lpw.csv" if not a.limit_videos else "smoke_lpw.csv"), index=False)
            (rd / "done.json").write_text(json.dumps(dict(variant=x, implementation="PyPupilEXT (EyeRecToo C++), default parameters",
                                                          frames=len(g), seconds_total=time.time() - t0)))
        e = d.err_reg_px.values
        print(f"{x}: frames {len(e)}  detected {d.detected.mean():.3f}  median {np.median(e):.2f}px  PDR@5 {(e <= 5).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
