#!/usr/bin/env python3
"""Regenerate the benchmark overview, penalty-free LPW figures and selective results."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import pymupdf

from revision_statistics import collect


COLORS = dict(frame="#777777", mean="#6da9da", gate="#0b4d88", gate_cons="#756bb1",
              gate_human="#d08d36", gate_pseudo="#d95f02", pure="#c51b7d",
              classic="#333333", excuse="#987426", gated_replay="#0b4d88", **{"else": "#4d8c36"})
LABELS = dict(frame="Single frame", mean="Temporal mean", gate="Temporal gate", gate_cons="Gate + consistency",
              gate_human="Human masks only", gate_pseudo="LPW pseudo-circles", pure="PuRe", classic="Dark pupil",
              excuse="ExCuSe", **{"else": "ElSe"})


def save(fig, out, name, png=False):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=.05)
    if png:
        fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=.05)
    plt.close(fig)


def box(ax, x, y, w, h, fill, edge=None):
    patch = FancyBboxPatch((x,y), w,h, boxstyle="round,pad=0.011,rounding_size=0.022",
                           facecolor=fill, edgecolor=edge or fill, linewidth=.8)
    ax.add_patch(patch)


def card(ax, y, label, description, color="#0b4d88", h=.130):
    box(ax, .071, y, .858, h, "#ffffff", "#d0deed")
    ax.text(.103, y+h-.043, label, fontsize=8.4, weight="bold", color=color, va="center")
    ax.text(.103, y+.023, description, fontsize=7.3, color="#29394a", va="bottom", linespacing=1.25)


def picture(ax, doc, crop, slot):
    image = doc[0].get_pixmap(matrix=pymupdf.Matrix(3,3), clip=pymupdf.Rect(crop), alpha=False)
    inset = ax.inset_axes(slot)
    inset.imshow(np.frombuffer(image.samples, dtype=np.uint8).reshape(image.height, image.width, 3),
                 interpolation="bilinear", aspect="equal")
    inset.set_axis_off()


def overview(original, out):
    # Eye thumbnails are reused from the author-supplied submitted overview.
    old = pymupdf.open(original)
    fig, axs = plt.subplots(1, 3, figsize=(8.1, 4.15), gridspec_kw={"wspace": .041,
                                 "width_ratios": [1, 1.14, 1]})
    fig.subplots_adjust(left=.006, right=.994, bottom=.01, top=.99)
    for ax, heading in zip(axs, ("a  Annotation sources", "b  Shared network", "c  Held-out evaluation")):
        ax.set(xlim=(0,1), ylim=(0,1))
        ax.set_axis_off()
        box(ax, .013, .018, .974, .964, "#ebf2f8")
        ax.text(.06, .931, heading, fontsize=10.3, va="center", weight="bold", color="#163352")

    a, b, c = axs
    box(a, .071, .543, .858, .321, "white", "#d0deed")
    a.text(.105, .821, "OpenEDS2020", fontsize=8.6, weight="bold", color="#0b4d88")
    a.text(.105, .773, "Near-eye infrared · 5 Hz", fontsize=7.2, color="#394c61")
    picture(a, old, (12, 60, 89, 106), (.090, .586, .40, .155))
    a.text(.545, .696, "Human masks", fontsize=7.0, color="#bf6c25", weight="bold")
    a.text(.545, .644, "Machine masks", fontsize=7.0, color="#40536a")
    a.text(.545, .589, "4 eye classes", fontsize=6.9, color="#40536a")
    box(a, .071, .239, .858, .255, "white", "#d0deed")
    a.text(.105, .454, "Labelled Pupils in the Wild", fontsize=8.3, weight="bold", color="#0b4d88")
    a.text(.105, .413, "Head-mounted infrared · 95 Hz", fontsize=7.2, color="#394c61")
    picture(a, old, (12, 164, 157, 199), (.110, .303, .78, .090))
    a.text(.105, .267, "Human pupil-center coordinates", fontsize=7.0, color="#bf6c25", weight="bold")
    card(a, .055, "Task-valid supervision", "Losses use available targets.", color="#108e85", h=.140)

    card(b, .707, "Shared encoder", "Spatial feature maps for each frame.", h=.152)
    card(b, .481, "Compared feature paths", "Single frame  ·  temporal mean\nLearned temporal gate", color="#108e85", h=.172)
    card(b, .271, "Decoder and read-outs", "Segmentation  ·  integral center\nAuxiliary pooled ellipse", h=.162)
    card(b, .055, "Annotation-aware loss", "Masks → segmentation and geometry\nCenters → localization", color="#bf6c25", h=.164)
    for y in (.673, .451, .240):
        b.annotate("", xy=(.5, y-.017), xytext=(.5, y+.031),
                   arrowprops=dict(arrowstyle="-|>", color="#699ac1", linewidth=1.1))

    card(c, .691, "Frozen four-fold benchmark", "OpenEDS2020 appearance clusters\nLPW participants", color="#0b4d88", h=.168)
    card(c, .506, "OpenEDS2020", "Human-mask segmentation\nAgreement of visible-pupil fits", color="#108e85", h=.143)
    card(c, .321, "LPW", "Image-space center error\nDetection coverage and PDR", color="#108e85", h=.143)
    card(c, .081, "Comparison and sensitivity", "Supervision and read-out ablations\nTemporal and detector comparisons\nParticipant or cluster uncertainty",
         color="#0b4d88", h=.190)

    save(fig, out, "figure1", png=True)
    old.close()


def lpw(work, analysis, out):
    keys = ["frame", "mean", "gate", "gate_pseudo", "pure", "else", "excuse", "classic"]
    summary = pd.read_csv(analysis / "detector_sampling_by_subject.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.5, 3.25), gridspec_kw={"width_ratios": [1.08, 1]})
    threshold = np.linspace(0, 20, 161)
    for v in keys:
        d = collect(work, v, "test_lpw.csv")
        e = d.err_reg_px.where(d.detected.astype(bool), np.inf) if "detected" in d else d.err_reg_px
        scores = np.stack([np.searchsorted(np.sort(x), threshold, side="right")/len(x)
                           for _, x in d.assign(error=e).groupby("seed").error])
        a.plot(threshold, scores.mean(axis=0), color=COLORS[v], linewidth=1.5, label=LABELS[v])
        if len(scores) > 1:
            a.fill_between(threshold, scores.min(axis=0), scores.max(axis=0), color=COLORS[v], alpha=.12)
    a.axvline(5, color="#555555", ls=":", lw=.8)
    a.set(xlim=(0,20), ylim=(0,1.01), xlabel="Error threshold (native px)", ylabel="All-frame pupil detection rate",
          title="a  Cumulative detection rate")
    a.legend(ncol=2, fontsize=6.6, frameon=False, loc="lower right", handlelength=1.5)
    focus = ["frame", "mean", "gate", "pure", "else", "excuse"]
    pivot = summary.groupby(["subject", "variant"]).detected_median_px.mean().unstack()[focus]
    for vals in pivot.to_numpy():
        b.plot(np.arange(len(focus)), vals, color="#a5aab0", linewidth=.5, alpha=.55)
    for idx, v in enumerate(focus):
        b.scatter(np.full(len(pivot),idx), pivot[v], s=9.5, color=COLORS[v], zorder=3, alpha=.88)
    b.set_yscale("log")
    b.set_xticks(range(len(focus)), [LABELS[v] for v in focus], rotation=37, ha="right")
    b.set(ylabel="Detected-frame median (native px)", title="b  Held-out participants")
    for ax in (a,b):
        ax.title.set_position((0,1))
        ax.title.set_ha("left")
        ax.grid(axis="y", color="#e7e9eb", linewidth=.6)
        ax.set_axisbelow(True)
    fig.tight_layout(pad=.85, w_pad=2.0)
    save(fig, out, "fig_lpw_pdr")


def forest(baseline, analysis, out):
    variants = ["frame", "mean", "gate_cons", "gate_human", "gate_pseudo"]
    d = pd.read_csv(analysis / "lpw_neural_grouped.csv")
    d = d[d.scheme.eq("all_available_seeds") & d.endpoint.eq("median_px")].set_index("comparator")
    oe = pd.read_csv(baseline / "paired_comparisons.csv")
    oe = oe[oe.family.str.contains("OpenEDS")].set_index("comparator")
    fig, axes = plt.subplots(1, 2, figsize=(7.45, 2.35), sharey=True)
    for ax, frame, scale, keys, heading, xlabel in (
        (axes[0], d, 1., ("difference", "low", "high"), "a  LPW participants", "Median error difference (px)"),
        (axes[1], oe, 1000., ("diff_ref_minus_comp", "ci_lo", "ci_hi"), "b  OpenEDS2020 clusters", r"mIoU difference ($\times 10^{-3}$)"),
    ):
        for i, variant in enumerate(variants):
            point, lo, hi = frame.loc[variant, list(keys)].to_numpy(dtype=float)*scale
            ax.errorbar(point, i, xerr=[[point-lo],[hi-point]], marker="o", color=COLORS[variant],
                        markersize=4, linewidth=1.25, capsize=2.1)
        ax.axvline(0, lw=.85, color="#7a7a7a", ls="--")
        ax.set(xlabel=xlabel, title=heading)
        ax.title.set_position((0,1))
        ax.title.set_ha("left")
        ax.set_yticks(range(len(variants)), [LABELS[v] for v in variants])
        ax.grid(axis="x", lw=.6, color="#eeeef0", zorder=0)
    axes[0].invert_yaxis()
    fig.tight_layout(pad=.8, w_pad=2)
    save(fig, out, "fig_forest")


def selective(analysis, out):
    path = analysis / "selective_localization.csv"
    if not path.exists():
        return
    d = pd.read_csv(path)
    fig, (a,b) = plt.subplots(1,2, figsize=(7.0, 2.85), sharex=True)
    for arm, name, col in (("gate_disagreement", "Gate, center disagreement", COLORS["gate"]),
                           ("pure_confidence", "PuRe, detector confidence", COLORS["pure"])):
        g = d[d.arm.eq(arm)].drop_duplicates(["coverage","large_error_fraction"]).sort_values("coverage")
        a.plot(100*g.coverage, 100*g.large_error_fraction, "-o", ms=4.0, label=name, color=col)
        b.plot(100*g.coverage, 100*g.end_to_end_pdr5, "-o", ms=4.0, label=name, color=col)
    a.set(ylabel="Large errors among accepted (%)", xlabel="Eligible frames accepted (%)", title="a  Conditional error risk")
    b.set(ylabel="All-frame PDR within 5 px (%)", xlabel="Eligible frames accepted (%)", title="b  End-to-end detection")
    for ax in (a,b):
        ax.title.set_position((0,1))
        ax.title.set_ha("left")
        ax.grid(axis="y", color="#e8eaec", linewidth=.6)
    b.legend(frameon=False, fontsize=7.3, loc="lower right")
    fig.tight_layout(pad=.8, w_pad=1.7)
    save(fig, out, "fig_selective")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "analysis", "original_overview", "output"):
        p.add_argument(f"--{arg.replace('_','-')}", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans", "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})
    overview(a.original_overview, a.output)
    lpw(a.work, a.analysis, a.output)
    forest(a.work / "results", a.analysis, a.output)
    selective(a.analysis, a.output)
