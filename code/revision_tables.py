#!/usr/bin/env python3
"""Generate the revision LaTeX tables and text values from the machine-readable results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


NAMES = {
    "frame": "Single frame", "mean": "Temporal mean", "gate": "Temporal gate (reference)",
    "gate_cons": "Gate + consistency", "gate_human": "Gate, human masks only",
    "gate_pseudo": "Gate + LPW pseudo-circles", "gate_lpw": "Gate, LPW only",
    "gate_openeds": "Gate, OpenEDS2020 only", "gate_T3": "Gate, 3 frames",
    "gate_causal": "Gate, causal 5 frames", "gate_gap": "Gate, pooled regression",
    "ritnet": "RITnet (segmentation only)", "ritnet_mt": "RITnet multi-task (BN)",
    "ritnet_mt_gn": "RITnet multi-task (GN)", "classic": "Dark-pupil baseline",
    "pure": "PuRe, native", "else": "ElSe, native", "excuse": "ExCuSe, native",
    "square192": r"PuRe, square $192\times192$", "aspect224x168": r"PuRe, $224\times168$",
    "causal_crop192": "PuRe, causal crop",
}
NEURAL = list(NAMES)[:14]
C = r"$\pm$"


def f(x, digits=2, signed=False):
    precision = f".{digits}f"
    if abs(x) < .5 * 10**(-digits):
        x = 0.
    value = format(x, ("+" if signed else "") + precision)
    return value.replace("-", r"$-$", 1) if value.startswith("-") else value


def interval(a, b, digits=2):
    return f"[{f(a, digits)}, {f(b, digits)}]"


def pval(p):
    return r"$<0.0001$" if p < .0001 else f(p, 4)


def trow(row):
    return " & ".join(str(value) for value in row) + r" \\"


def table(label, caption, width, headers, rows, full=False):
    content = [
        r"\begin{table}[H]", f"\\caption{{{caption}\\label{{{label}}}}}",
        *([r"\begin{adjustwidth}{-\extralength}{0cm}"] if full else []),
        r"\centering\small", r"\setlength{\tabcolsep}{3.5pt}",
        f"\\begin{{tabular}}{{{width}}}", r"\toprule",
        trow([f"\\textbf{{{x}}}" for x in headers]), r"\midrule",
        *[trow(x) if not isinstance(x, str) else x for x in rows],
        r"\bottomrule", r"\end{tabular}",
        *([r"\end{adjustwidth}"] if full else []), r"\end{table}", "",
    ]
    return "\n".join(content)


def main_tables(src, analysis, out):
    all_data = pd.read_csv(src / "lpw_by_seed.csv")
    core_rows = []
    for key in NEURAL:
        d = all_data[all_data.variant.eq(key)]
        selected = []
        for col, mult in (("mean_px", 1), ("median_px", 1), ("pdr5", 100),
                          ("pdr10", 100), ("fail20", 100)):
            a = d[col] * mult
            selected.append(f(a.mean()) + (f" {C} {f(a.std())}" if len(d) > 1 else ""))
        core_rows.append([NAMES[key], len(d), *selected])
    core = table("tab:lpw", r"LPW localization in native-image pixels on all 22 held-out participants. Entries are pooled scores and, for multi-seed variants, mean $\pm$ SD of those scores across seeds. PDR5 and PDR10 refer to the proportions within 5 and 10~px. Failure is error above 20~px.",
                 "lcccccc", ("Learned configuration", "$n$ seeds", "Mean (px)", "Median (px)", r"PDR5 (\%)", r"PDR10 (\%)", r"Fail (\%)"), core_rows, True)

    d = pd.read_csv(analysis / "detector_sampling_summary.csv").set_index("variant")
    rows = []
    for v in ("pure", "square192", "aspect224x168", "causal_crop192", "else", "excuse", "classic", "gate"):
        r = d.loc[v]
        rows.append([NAMES[v], f(100*r.coverage), f(r.detected_median_px), f(r.detected_mean_px),
                     f(100*r.detected_pdr5), f(100*r.pdr5), f(100*r.failure20)])
    detector = table("tab:classical", r"LPW detector sampling and rejection on all 130,850 valid frames. Detected-only summaries use each method's successful detections. All-frame PDR5 and miss-or-error above 20~px use the full set. Gated model scores average three seeds.",
                     "lcccccc", ("Method", r"Coverage (\%)", "Det. med. (px)", "Det. mean (px)",
                                   r"Det. PDR5 (\%)", r"All PDR5 (\%)", r"Miss/$>20$ (\%)"), rows, True)
    (out / "review_lpw.tex").write_text(core + "\n" + detector)

    d = pd.read_csv(analysis / "lpw_neural_grouped.csv")
    lp = d[d.scheme.eq("all_available_seeds") & d.endpoint.eq("median_px")]
    oe = pd.read_csv(src / "paired_comparisons.csv")
    oe = oe[oe.family.str.contains("OpenEDS")].set_index("comparator")
    rows = [r"\multicolumn{8}{l}{\textit{LPW median error in px, per participant}}\\"]
    for r in lp.itertuples():
        rows.append([NAMES[r.comparator], r.n, f(r.ref), f(r.comp), f(r.difference),
                     interval(r.low, r.high), pval(r.p_holm), f(r.r)])
    rows.extend([r"\midrule", r"\multicolumn{8}{l}{\textit{OpenEDS2020 foreground mIoU, per appearance cluster}}\\"])
    for v in lp.comparator:
        r = oe.loc[v]
        rows.append([NAMES[v], int(r.n_units), f(r.ref_mean, 4), f(r.comp_mean, 4), f(r.diff_ref_minus_comp, 4),
                     interval(r.ci_lo, r.ci_hi, 4), pval(r.p_holm), f(r.effect_rb)])
    paired = table("tab:stats", r"Learned-model comparisons with the gated reference. Difference and rank-biserial effect $r_{rb}$ are reference minus comparator. Positive mIoU and negative LPW error favor the reference. Holm-adjusted signed-rank tests are applied within their respective learned-only endpoint families.",
                   "lccccccc", ("Comparator", "$n$", "Ref.", "Comp.", "Difference", r"95\% CI",
                                r"$p_{\mathrm{Holm}}$", "$r_{rb}$"), rows, True)
    arch = pd.read_csv(src / "paired_architecture.csv")
    rows = []
    for key, title, decimals, scale in (
        ("median error (px), per participant", "LPW median error (px) per participant", 2, 1.0),
        ("PDR@5px, per participant", "LPW PDR at 5 px (percentage points) per participant", 2, 100.0),
        ("fg-mIoU, per group", "OpenEDS2020 foreground mIoU per appearance cluster", 4, 1.0),
    ):
        rows.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{title}}}}}\\")
        for r in arch[arch.family.str.contains(key, regex=False)].itertuples():
            rows.append([NAMES[r.comparator], r.n_units, f(r.ref_mean*scale, decimals), f(r.comp_mean*scale, decimals),
                         f(r.diff_ref_minus_comp*scale, decimals), interval(r.ci_lo*scale, r.ci_hi*scale, decimals),
                         pval(r.p_holm)])
    architecture = table("tab:arch", r"Comparison of the study's single-frame model with RITnet adaptations under the benchmark recipe. References and signed differences use independent LPW participants or OpenEDS2020 appearance clusters as units. Holm correction applies separately within each endpoint.",
                         "lcccccc", ("RITnet adaptation", "$n$", "Single frame", "RITnet", "Difference",
                                      r"95\% CI", r"$p_{\mathrm{Holm}}$"), rows, True)
    (out / "review_paired.tex").write_text(paired + "\n" + architecture)


def validation_tables(src, analysis, portable, out):
    fc = pd.read_csv(analysis / "fold_composition.csv").set_index(["fold", "role"])
    rows = []
    for i in range(4):
        vals = fc.loc[i].reindex(["train", "val", "test"])
        parts = ["/".join(str(n) for n in vals[col]) for col in
                 ("openeds_groups", "openeds_sequences", "openeds_human_frames", "lpw_participants", "lpw_valid_frames")]
        rows.append([i+1, *parts])
    fold = table("tab:foldcomposition", r"Frozen folds. Each cell lists training/validation/test counts. The first three columns of counts refer to OpenEDS2020; the final two refer to LPW. The fold IDs in the code are zero-based.",
                 "lccccc", ("Fold", "Clusters", "Sequences", "Human frames", "Participants", "Valid LPW frames"), rows, True)

    d = pd.read_csv(analysis / "cluster_sensitivity.csv")
    v = pd.read_csv(analysis / "openeds_sensitivity_pairs.csv").set_index(["threshold", "comparator"])
    rows = []
    for r in d.itertuples():
        rows.append([f(r.threshold), r.components, r.singleton_components, f(r.median_sequences, 1),
                     r.max_sequences, r.multi_fold_components, r.retained_human_frames,
                     f(v.loc[(r.threshold, "gate_human")].difference, 4),
                     f(v.loc[(r.threshold, "mean")].difference, 4)])
    clusters = table("tab:clusters", r"Appearance-threshold sensitivity with frozen models. The duplicate-hash links remain in all conditions. Components spanning more than one original test fold are excluded from score recomputation. The final columns give gated-reference minus comparator cluster mIoU for the retained sample.",
                     "ccccccccc", (r"$\rho$", "Clusters", "Singletons", "Med. size", "Max. size", "Cross-fold",
                                    "Human frames", "vs. Human", "vs. Mean"), rows, True)

    ck = pd.read_csv(analysis / "checkpoint_sensitivity_summary.csv").set_index(["group", "policy"])
    rows = []
    for k, title in (("seg_only","Segmentation only"), ("w005","0.005"), ("w010","0.010 (used)"),
                     ("w020","0.020"), ("center_only","Localization only")):
        joint, core = ck.loc[("all_joint", k)], ck.loc[("core_frame_mean_gate", k)]
        rows.append([title, f"{int(core.same_step)}/{int(core.n)}", f"{int(joint.same_step)}/{int(joint.n)}",
                     f(core.median_delta_miou, 4), f(core.max_abs_delta_miou, 4),
                     f(core.median_delta_px, 3), f(core.max_abs_delta_px, 3)])
    ckpt = table("tab:checkpoint", r"Checkpoint selection sensitivity using archived validation trajectories. The two selection columns count runs returning the same step as the original score. The remaining values describe validation shifts for the 36 frame, mean and gate runs. Other checkpoints' test results are unavailable.",
                 "lcccccc", ("Center weight", "Core same", "Joint same", "Med. mIoU shift", "Max. abs.",
                                "Med. px shift", "Max. abs."), rows, True)

    d = pd.read_csv(analysis / "detector_common_frames_pairs.csv").set_index(["comparator", "endpoint"])
    rows = []
    for k in ("pure", "square192", "aspect224x168", "causal_crop192", "else", "excuse", "classic"):
        common = d.loc[(k, "median_common")]
        cells = [NAMES[k], f"{int(common.gate_wins)}/{int(common.other_wins)}",
                 f(common.difference)+r"~"+interval(common.low, common.high)]
        for cap in (20, 40, 80):
            r = d.loc[(k, f"bounded{cap}_px")]
            cells.append(f(r.difference)+r"~"+interval(r.low, r.high))
        rows.append(cells)
    paired = table("tab:detectorpaired", r"Participant-level detector sensitivity. Wins are gated reference/comparator on the same detected frames. Entries are mean reference-minus-comparator differences in px and 95\% participant bootstrap intervals. Bounded losses use every frame. The cap is the loss on missing detections.",
                   "@{}lccccc@{}", ("Detector", "Wins", "Common median", "Cap 20", "Cap 40", "Cap 80"), rows, True)

    pdr = pd.read_csv(analysis / "lpw_neural_grouped.csv")
    pdr = pdr[pdr.scheme.eq("all_available_seeds") & pdr.endpoint.eq("pdr5")]
    rows = [[NAMES[r.comparator], f(r.ref*100), f(r.comp*100), f(r.difference*100),
             interval(r.low*100, r.high*100), pval(r.p_holm)] for r in pdr.itertuples()]
    sec = table("tab:stats2", r"Participant-level PDR at 5 pixels on LPW, reported as percentages and paired percentage-point differences. Reference minus comparator. Two decimals retain effects smaller than one percentage point.",
                "lccccc", ("Comparator", "Ref.", "Comp.", "Difference", r"95\% CI", r"$p_{\mathrm{Holm}}$"),
                rows, True)

    proj = pd.read_csv(analysis / "fixed_diameter_projection.csv").set_index("degrees")
    rows = [[str(deg), f(proj.loc[deg].projected_equivalent, 3),
             f(proj.loc[deg].baseline_relative_percent, 2), f(proj.loc[deg].ratio_coprojecting_iris, 3)]
            for deg in (0, 15, 30, 45, 60)]
    projection = table("tab:projection", r"Analytical fixed-aperture control. Physical aperture is fixed in all rows. Projected diameter is in arbitrary image units, and the third column is change relative to zero tilt. The final column uses an ideal co-projecting iris with diameter three times the pupil's.",
                       "cccc", ("Tilt (degrees)", "Projected diameter", r"Change (\%)", "Ratio to iris"), rows)

    extras = []
    if (analysis / "inference_summary.csv").exists():
        d = pd.read_csv(analysis / "inference_summary.csv").set_index(["variant", "condition"])
        rows = []
        for kind in ("clean", "dark", "contrast", "blur", "noise", "lowres", "occlusion", "stride2", "stride4"):
            values = [dict(clean="Clean (stride 1)", dark="Darkened", contrast="Reduced contrast",
                           blur="Gaussian blur", noise="Gaussian noise", lowres="Resolution loss",
                           occlusion="Top-band attenuation", stride2="Clean with stride 2",
                           stride4="Clean with stride 4")[kind]]
            for v in ("frame", "mean", "gate"):
                if (v, kind) not in d.index:
                    values.extend(["---", "---"])
                    continue
                r = d.loc[(v, kind)]
                values.extend([f(r.median_px), interval(r.delta_ci_low, r.delta_ci_high)])
            rows.append(values)
        extras.append(table("tab:replay",
                            r"Frozen-checkpoint replay on 821 LPW frames using seed~0. Medians are pooled absolute errors (px). Each CI refers to the mean of within-participant changes in median error from that variant's clean stride-1 result. A single-frame model has no stride comparison.",
                            "lcccccc", ("Condition", "Frame med.", "Change CI", "Mean med.", "Change CI", "Gate med.", "Change CI"),
                            rows, True))
        extras.append(r"""\begin{figure}[H]
\centering
\resfig{figures/fig_selective.pdf}{0.95\textwidth}
\caption{Selective localization on the 821-frame LPW replay. The gated model ranks frames by increasing distance between its center and its pupil-mask centroid. PuRe uses its reported detection confidence, keeping tied groups together. Risks are conditional on accepted centers; the horizontal axis is the fraction of all eligible frames accepted.\label{fig:selective}}
\end{figure}
""")
    extras.append(r"""\begin{figure}[H]
\begin{adjustwidth}{-\extralength}{0cm}
\centering
\resfig{figures/fig_robustness.pdf}{\linewidth}
\end{adjustwidth}
\caption{Original exploratory corruption severity sweep on fold~0, seed~0. Severity 0 represents the unmodified input. The plots describe this fold and seed.\label{fig:robust}}
\end{figure}
""")
    (out / "review_diagnostics.tex").write_text("\n".join([fold, clusters, ckpt, paired, sec, projection, *extras]))
    deployment(src, portable, out)


def deployment(src, portable, out):
    history = pd.read_csv(src / "deployment.csv")
    data = json.loads((portable / "onnx_parity_revision.json").read_text())
    rows = []
    for v in ("frame", "gate"):
        for runtime, label in (("PyTorch-cpu","PyTorch CPU (historical)"), ("PyTorch-mps","PyTorch MPS (historical)")):
            rec = history[history.variant.eq(v) & history.runtime.eq(runtime)].iloc[0]
            rows.append([NAMES[v], label, rec["T"], f(data["results"][v]["active_parameters"]/1e6, 3),
                         f(rec.median_ms, 1), f(rec.p95_ms, 1)])
    for v in ("frame", "gate"):
        r = data["results"][v]
        rows.append([NAMES[v], "ONNX CPU (revision)", r["T"], f(r["active_parameters"]/1e6, 3),
                     f(r["median_ms"], 1), f(r["p95_ms"], 1)])
    caption = (r"Batch-one latency in ms per preprocessed clip. Historical PyTorch records use 100 timed iterations."
               rf" The revision ONNX CPU measurements use {data['ort_threads']} runtime threads and 50 iterations on macOS.")
    (out / "review_deploy.tex").write_text(table("tab:deploy", caption, "llcccc",
        ("Model", "Runtime", "$T$", "Active params. (M)", "Median (ms)", "95th pct. (ms)"), rows, True))


def numbers(analysis, out):
    probes = pd.read_csv(analysis / "regression_probe_summary.csv").set_index("grid")
    selective = "The selective-replay results are being reconciled."
    replay = "The replay results are being reconciled."
    if (analysis / "selective_localization.csv").exists():
        d = pd.read_csv(analysis / "selective_localization.csv").set_index(["arm", "point"])
        a = d.loc[("gate_disagreement", "all_output")]
        b = d.loc[("gate_disagreement", "coverage_80")]
        c = d.loc[("gate_disagreement", "full_available")]
        selective = (f"The disagreement score was available on {int(c.accepted)} of {int(c.total)} sampled frames. "
                     f"With all {int(a.total)} centers, {100*a.large_error_fraction:.2f}\\% exceeded 20~px. "
                     f"Retaining the lowest-disagreement {int(b.accepted)} frames ({100*b.coverage:.1f}\\% coverage) "
                     f"gave {100*b.large_error_fraction:.2f}\\% large errors among accepted frames, while the all-frame "
                     f"PDR at 5~px fell from {100*a.end_to_end_pdr5:.2f}\\% to {100*b.end_to_end_pdr5:.2f}\\%. "
                     r"PuRe confidence kept 665 frames (81.0\% coverage) with 0.90\% large errors among retained detections. "
                     r"Figure~\ref{fig:selective} shows these exploratory trade-offs for the sampled cohort.")
        d = pd.read_csv(analysis / "inference_summary.csv").set_index(["variant", "condition"])
        gate = [d.loc[("gate", k)] for k in ("clean", "stride2", "stride4")]
        mean = [d.loc[("mean", k)] for k in ("clean", "stride2", "stride4")]
        replay = (f"Gated pooled medians at strides 1, 2 and 4 were {gate[0].median_px:.2f}, {gate[1].median_px:.2f} "
                  f"and {gate[2].median_px:.2f}~px. Temporal-mean medians were {mean[0].median_px:.2f}, {mean[1].median_px:.2f} "
                  f"and {mean[2].median_px:.2f}~px. "
                  r"Table~\ref{tab:replay} reports corruption results and intervals for changes from clean. "
                  r"The gated mixing coefficient averaged 0.428 on clean clips and ranged from 0.411 to 0.431 across the six corruptions. "
                  "The per-participant perturbation summaries and gate statistics are available in the review package.")
    content = [
        rf"\newcommand{{\ProbeGlobal}}{{{probes.loc[1].median_px:.2f}}}",
        rf"\newcommand{{\ProbeSpatial}}{{{probes.loc[4].median_px:.2f}}}",
        rf"\newcommand{{\SelectiveParagraph}}{{{selective}}}",
        rf"\newcommand{{\ReplayParagraph}}{{{replay}}}", "",
    ]
    (out / "review_numbers.tex").write_text("\n".join(content))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "analysis", "portable", "output"):
        p.add_argument(f"--{arg}", required=True, type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    main_tables(a.baseline, a.analysis, a.output)
    validation_tables(a.baseline, a.analysis, a.portable, a.output)
    numbers(a.analysis, a.output)
