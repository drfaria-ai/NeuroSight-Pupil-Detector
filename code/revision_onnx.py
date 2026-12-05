#!/usr/bin/env python3
"""Export the fold-0 seed-0 checkpoints and check ONNX parity on 96 frozen cohort clips."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch

import ns_bench as bench


def positional_subset(n, count):
    if n < count:
        raise ValueError("Insufficient held-out records")
    return np.linspace(0, n - 1, count, dtype=int)


def clips(work, cache, output):
    groups = json.loads((work / "splits/folds.json").read_text())
    lpwm = pd.read_csv(cache / "clip_manifest.csv", dtype={"subject": str, "video": str})
    choices = lpwm[lpwm.subject.map(groups["lpw"]["0"]).eq("test")]
    lpw = choices.iloc[positional_subset(len(choices), 64)]
    premade = np.load(cache / "lpw_sample.npy", mmap_mode="r")
    # LPW sample offsets are -8, -4, -2, -1, 0, 1, 2, 4, 8.
    lpw_clips = premade[lpw.index.to_numpy(), 2:7]
    om = pd.read_csv(work / "cache/openeds_meta.csv")
    choices = om[(om.has_human == 1) & om.group.map(groups["openeds"]["0"]).eq("test")]
    openeds = choices.iloc[positional_subset(len(choices), 32)]
    frames = np.load(work / "cache/openeds_img.npy", mmap_mode="r")
    ix = np.clip(openeds.idx.to_numpy()[:, None] + np.arange(-2, 3),
                 openeds.vstart.to_numpy()[:, None], openeds.vend.to_numpy()[:, None])
    oe_clips = frames[ix]
    if lpw_clips.shape != (64, 5, 192, 192) or oe_clips.shape != (32, 5, 192, 192):
        raise ValueError("Unexpected export clip shape")
    lpw_ids = lpw[["idx", "subject", "video", "frame"]].assign(dataset="LPW")
    oe_ids = openeds[["idx", "seq", "frame"]].assign(dataset="OpenEDS2020")
    pd.concat([lpw_ids, oe_ids], ignore_index=True).to_csv(output / "onnx_clip_manifest.csv", index=False)
    return np.concatenate([lpw_clips, oe_clips])


def evaluate(model, inputs, filename, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(filename), sess_options=options, providers=["CPUExecutionProvider"])
    worst_logits = 0.0
    worst_geometry = 0.0
    worst_center = 0.0
    exact_pixels = []
    for clip in inputs:
        x = clip[None]
        with torch.inference_mode():
            logit, geo, _ = model(torch.from_numpy(x))
        y, g, _ = session.run(None, {"image_clip": x})
        d_logits = np.abs(logit.numpy() - y)
        d_geo = np.abs(geo.numpy() - g)
        worst_logits = max(worst_logits, float(d_logits.max()))
        worst_geometry = max(worst_geometry, float(d_geo.max()))
        worst_center = max(worst_center, float(np.max(np.linalg.norm(d_geo[:, :2] * [640, 480], axis=1))))
        exact_pixels.append(float((logit.numpy().argmax(1) == y.argmax(1)).mean()))
    if worst_logits > 0.003 or worst_center > 0.02 or min(exact_pixels) < .9995:
        raise AssertionError(f"ONNX parity exceeded tolerance for {filename.name}")

    test = {"image_clip": inputs[0:1]}
    for _ in range(8):
        session.run(None, test)
    timings = []
    for _ in range(50):
        start = time.perf_counter()
        session.run(None, test)
        timings.append(1000*(time.perf_counter()-start))
    return dict(clips=len(inputs), max_logit_abs_diff=worst_logits, max_geometry_abs_diff=worst_geometry,
                max_center_shift_px_640x480=worst_center, min_pixel_mask_agreement=min(exact_pixels),
                mean_pixel_mask_agreement=float(np.mean(exact_pixels)), median_ms=float(np.median(timings)),
                p95_ms=float(np.quantile(timings, .95)), bytes=filename.stat().st_size,
                sha256=hashlib.sha256(filename.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    data = clips(args.work, args.cache, args.output)
    exports = {}
    for variant in ("frame", "gate"):
        model, ck = bench.load_model(args.work / "runs" / "fold0" / f"{variant}_s0/best.pt", torch.device("cpu"))
        t = ck["cfg"][1]
        x = np.ascontiguousarray(data[:, 2:3] if t == 1 else data, dtype=np.float32)[:, :, None] / 127.5 - 1.0
        path = args.output / f"neurosight_{variant}_fold0_seed0.onnx"
        torch.onnx.export(model, torch.from_numpy(x[0:1]), str(path), opset_version=17,
                          input_names=["image_clip"], output_names=["segmentation_logits", "geometry", "gate_mean"],
                          dynamo=False, do_constant_folding=True)
        graph = onnx.load(path)
        onnx.checker.check_model(graph)
        stored = sum(p.numel() for p in model.parameters())
        dormant = sum(p.numel() for p in model.gate.parameters()) if t == 1 else 0
        active = sum(int(np.prod(init.dims)) for init in graph.graph.initializer)
        if active != stored - dormant:
            raise AssertionError(f"ONNX graph parameter count differs from active module path: {active}, stored {stored}")
        exports[variant] = dict(T=t, stored_parameters=stored, active_parameters=stored-dormant,
                                **evaluate(model, x, path, args.threads))
        print(variant, exports[variant], flush=True)
    report = dict(platform=platform.platform(), torch=torch.__version__, onnx=onnx.__version__,
                  onnxruntime=ort.__version__, ort_threads=args.threads,
                  opset=17, results=exports)
    (args.output / "onnx_parity_revision.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
