#!/usr/bin/env python3
"""Recompute the revision analyses from frozen predictions, split files and validation histories."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


CLASSICAL = ("classic", "pure", "else", "excuse")
NEURAL = ("frame", "mean", "gate", "gate_cons", "gate_human", "gate_pseudo",
          "gate_lpw", "gate_openeds", "gate_T3", "gate_causal", "gate_gap")
COMPARE = ("frame", "mean", "gate_human", "gate_pseudo", "gate_cons")
CONF_COLUMNS = [f"{kind}{c}" for kind in ("tp", "fp", "fn") for c in range(1, 4)]
MISSING_LABELS = ["sha256", "dhash"]


def bootstrap(values, seed=47015):
    data = np.asarray(values, dtype=float)
    if not np.isfinite(data).all() or not len(data):
        raise ValueError("Invalid independent-unit bootstrap input")
    draw = np.random.default_rng(seed).integers(len(data), size=(10000, len(data)))
    return np.quantile(data[draw].mean(axis=1), [.025, .975])


def stats(difference):
    d = np.asarray(difference, dtype=float)
    d = d[np.isfinite(d)]
    low, high = bootstrap(d)
    nonzero = d[d != 0]
    if not len(nonzero):
        return dict(n=len(d), difference=0., low=low, high=high, p=1., r=0.)
    ranks = rankdata(abs(nonzero))
    method = "exact" if len(nonzero) <= 25 and len(nonzero) == len(d) and len(set(ranks)) == len(ranks) else "approx"
    return dict(n=len(d), difference=d.mean(), low=low, high=high,
                p=wilcoxon(d, method=method).pvalue, r=(np.sign(nonzero) * ranks).sum() / ranks.sum())


def holm(p_values):
    p = np.asarray(p_values)
    order = np.argsort(p)
    corrected = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))).clip(0, 1)
    result = np.empty_like(corrected)
    result[order] = corrected
    return result


def collect(work, variant, filename):
    prefix = f"{variant}_s"
    outputs = []
    for fold in range(4):
        for path in sorted((work / "runs" / f"fold{fold}").glob(f"{prefix}*/{filename}")):
            seed = int(path.parent.name.removeprefix(prefix))
            df = pd.read_csv(path, dtype={"subject": str, "video": str})
            outputs.append(df.assign(seed=seed, fold=fold))
    data = pd.concat(outputs, ignore_index=True)
    if data.duplicated(["i", "seed"]).any():
        raise ValueError(f"Duplicate {variant} {filename} predictions")
    return data


def miou(values):
    tp, fp, fn = np.split(np.asarray(values), 3, axis=-1)
    return (tp / np.maximum(tp + fp + fn, 1)).mean(axis=-1)


def write(df, out, filename):
    df.to_csv(out / filename, index=False)


def grouping(work, out):
    frozen = json.loads((work / "splits/folds.json").read_text())
    split = pd.read_csv(work / "splits/openeds_split.csv", dtype={"dhash": str, "sha256": str})
    split["has_human"] = split.human.notna()
    inv = pd.read_csv(work / "inventory/openeds_inventory.csv",
                      dtype={"dhash": str, "sha256": str}, keep_default_na=False)
    inv = inv[inv.on_disk == 1]
    seq = sorted(inv.seq.unique(), key=lambda s: int(s.split("_")[-1]))
    files = work / "inventory"
    if (files / "openeds_thumbs.npy").exists():
        thumbnails = np.load(files / "openeds_thumbs.npy", mmap_mode="r")
        means = np.stack([thumbnails[inv.index[inv.seq == key]].mean(0) for key in seq])
        normalized = (means - means.mean(1, keepdims=True)) / (means.std(1, keepdims=True) + 1e-6)
        correlation = normalized @ normalized.T / normalized.shape[1]
        np.savez_compressed(out / "openeds_sequence_correlations.npz", seq=np.asarray(seq), correlation=correlation)
    else:
        with np.load(files / "openeds_sequence_correlations.npz", allow_pickle=False) as record:
            if not np.array_equal(record["seq"], seq):
                raise ValueError("Frozen correlation matrix does not match the sequence inventory")
            correlation = record["correlation"]
    if correlation.shape != (len(seq), len(seq)) or not np.isfinite(correlation).all():
        raise ValueError("Invalid sequence appearance matrix")
    duplicate_links = set()
    for col in MISSING_LABELS:
        for _, members in inv.groupby(col).seq:
            u = sorted({seq.index(s) for s in members})
            duplicate_links.update((u[0], j) for j in u[1:])

    memberships = split[["seq", "group"]].drop_duplicates().set_index("seq").group.reindex(seq)
    if memberships.isna().any():
        raise ValueError("Inventory and frozen splits disagree")
    test_fold = {group: int(f) for f, mapping in frozen["openeds"].items()
                 for group, role in mapping.items() if role == "test"}
    fold_per_sequence = memberships.map(test_fold)
    oe_predictions = {v: collect(work, v, "test_openeds.csv") for v in ("gate", *COMPARE)}
    human_n = int(split.has_human.sum())
    if any(len(frame) != 3 * human_n for frame in oe_predictions.values()):
        raise ValueError("OpenEDS human-label coverage is incomplete")
    if any(not frame.fold.eq(frame.seq.map(fold_per_sequence)).all() for frame in oe_predictions.values()):
        raise ValueError("OpenEDS test fold identity is inconsistent")

    composition = []
    lpw = pd.read_csv(work / "splits/lpw_split.csv", dtype={"subject": str, "video": str})
    for f in frozen["openeds"]:
        oe_roles = split.group.map(frozen["openeds"][f])
        lp_roles = lpw.subject.map(frozen["lpw"][f])
        if oe_roles.isna().any() or lp_roles.isna().any():
            raise ValueError("Unassigned fold member")
        for role in ("train", "val", "test"):
            eye = split[oe_roles.eq(role)]
            participants = lpw[lp_roles.eq(role)]
            for other in ("train", "val", "test"):
                if role < other:
                    for key in ("seq", "group", *MISSING_LABELS):
                        if set(eye[key]) & set(split.loc[oe_roles.eq(other), key]):
                            raise ValueError(f"Fold {f}: overlap in {key}")
            composition.append(dict(fold=int(f), role=role, openeds_groups=eye.group.nunique(),
                                    openeds_sequences=eye.seq.nunique(), openeds_frames=len(eye),
                                    openeds_human_frames=int(eye.has_human.sum()),
                                    lpw_participants=participants.subject.nunique(),
                                    lpw_subject_ids=",".join(sorted(participants.subject.unique(), key=int)),
                                    lpw_videos=len(participants), lpw_valid_frames=participants.valid_labels.sum()))

    summaries, components, sensitivity, pairs = [], [], [], []
    for threshold in (.95, .98, .99):
        parent = list(range(len(seq)))

        def root(i):
            while i != parent[i]:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        linked = (np.triu(correlation, k=1) > threshold).nonzero()
        for i, j in zip(*linked):
            parent[root(i)] = root(j)
        for i, j in sorted(duplicate_links):
            parent[root(i)] = root(j)

        group = pd.Series({s: f"C{root(i):03d}" for i, s in enumerate(seq)})
        if threshold == .98:
            left = pd.crosstab(memberships, group).gt(0)
            if not (left.sum(axis=0).eq(1).all() and left.sum(axis=1).eq(1).all()):
                raise ValueError("0.98 grouping does not recreate the frozen components")

        seq_info = pd.DataFrame(dict(seq=seq, frozen_group=memberships, component=group,
                                     frozen_test_fold=fold_per_sequence))
        seq_info["human_frames"] = seq_info.seq.map(split.groupby("seq").has_human.sum())
        profile = seq_info.groupby("component").agg(sequences=("seq", "size"),
                                                     folds=("frozen_test_fold", "nunique"),
                                                     human_frames=("human_frames", "sum"))
        pure_groups = profile.index[profile.folds.eq(1)]
        seq_info["entire_component_in_fold"] = seq_info.component.isin(pure_groups)
        seq_info["threshold"] = threshold
        components.append(seq_info)
        kept = seq_info[seq_info.entire_component_in_fold]
        sizes = profile.sequences
        cross = int(np.sum(fold_per_sequence.iloc[linked[0]].to_numpy() !=
                           fold_per_sequence.iloc[linked[1]].to_numpy()))
        summaries.append(dict(threshold=threshold, components=len(profile), singleton_components=(sizes == 1).sum(),
                              min_sequences=sizes.min(), median_sequences=sizes.median(),
                              max_sequences=sizes.max(), cross_fold_links=cross,
                              multi_fold_components=(profile.folds > 1).sum(),
                              all_openeds_human_frames=human_n, retained_human_frames=kept.human_frames.sum(),
                              retained_components_with_human=((profile.folds == 1) & (profile.human_frames > 0)).sum()))
        scores = {}
        for variant, d in oe_predictions.items():
            valid = d[d.seq.isin(kept.seq)].copy()
            if len(valid) != 3 * kept.human_frames.sum():
                raise ValueError("OpenEDS sensitivity denominator mismatch")
            valid["component"] = valid.seq.map(group)
            sums = valid.groupby(["seed", "component"])[CONF_COLUMNS].sum()
            units = pd.Series(miou(sums), index=sums.index).groupby("component").mean()
            pooled = miou(valid.groupby("seed")[CONF_COLUMNS].sum()).mean()
            sensitivity.append(dict(threshold=threshold, variant=variant, pooled_miou=pooled,
                                    component_mean_miou=units.mean(), n_components=len(units)))
            scores[variant] = units
        for variant in COMPARE:
            pairs.append(dict(threshold=threshold, comparator=variant, **stats(scores["gate"] - scores[variant])))
    write(pd.DataFrame(composition), out, "fold_composition.csv")
    write(pd.DataFrame(summaries), out, "cluster_sensitivity.csv")
    write(pd.concat(components, ignore_index=True), out, "cluster_assignments.csv")
    write(pd.DataFrame(sensitivity), out, "openeds_sensitivity.csv")
    write(pd.DataFrame(pairs), out, "openeds_sensitivity_pairs.csv")

    cross_pairs = []
    i, j = np.triu_indices(len(seq), k=1)
    for a, b in zip(i, j):
        if fold_per_sequence.iloc[a] != fold_per_sequence.iloc[b]:
            cross_pairs.append(dict(seq_a=seq[a], seq_b=seq[b], fold_a=fold_per_sequence.iloc[a],
                                    fold_b=fold_per_sequence.iloc[b], correlation=correlation[a, b]))
    write(pd.DataFrame(cross_pairs).sort_values("correlation", ascending=False), out, "cross_fold_appearance_pairs.csv")


def checkpoint(work, out):
    policies = dict(seg_only=0., w005=.005, w010=.01, w020=.02, center_only=np.inf)
    rows = []
    for hist in sorted((work / "runs").glob("fold*/*/history.csv")):
        d = pd.read_csv(hist)
        info = json.loads((hist.parent / "done.json").read_text())
        if not {"val_oe_miou", "val_lp_median_px"}.issubset(d) or info["variant"] in ("gate_lpw", "gate_openeds", "ritnet"):
            continue
        if not np.allclose(d.val_oe_miou - .01 * d.val_lp_median_px, d.select_score, atol=1e-12):
            raise ValueError(f"Archived selection rule mismatch: {hist}")
        for rule, weight in policies.items():
            score = -d.val_lp_median_px if np.isinf(weight) else d.val_oe_miou - weight * d.val_lp_median_px
            best = -np.inf
            row = None
            for index, candidate in score.items():
                if candidate > best + 1e-6:
                    best = candidate
                    row = d.loc[index]
            if rule == "w010" and row.step != info["best_step"]:
                raise ValueError(f"Cannot reproduce original selected step: {hist}")
            h = d[d.step.eq(info["best_step"])].iloc[0]
            rows.append(dict(variant=info["variant"], seed=info["seed"], fold=int(hist.parents[1].name[4:]),
                             policy=rule, step=int(row.step), original_step=int(h.step),
                             same_step=row.step == h.step, val_miou=row.val_oe_miou,
                             val_median_px=row.val_lp_median_px, delta_miou=row.val_oe_miou - h.val_oe_miou,
                             delta_median_px=row.val_lp_median_px - h.val_lp_median_px))
    d = pd.DataFrame(rows)
    write(d, out, "checkpoint_sensitivity_runs.csv")
    groups = [("all_joint", d), ("core_frame_mean_gate", d[d.variant.isin(("frame", "mean", "gate"))])]
    report = []
    for group, subset in groups:
        for k, rows in subset.groupby("policy", sort=False):
            report.append(dict(group=group, policy=k, n=len(rows), same_step=rows.same_step.sum(),
                               median_delta_miou=rows.delta_miou.median(),
                               max_abs_delta_miou=rows.delta_miou.abs().max(),
                               median_delta_px=rows.delta_median_px.median(),
                               max_abs_delta_px=rows.delta_median_px.abs().max()))
    write(pd.DataFrame(report), out, "checkpoint_sensitivity_summary.csv")

    fit = pd.DataFrame([dict(fold=int(p.parents[1].name[4:]), variant=p.parent.name.rsplit("_s", 1)[0],
                             **{k: v for k, v in pd.read_csv(p).iloc[-1].items() if k in
                                ("step", "lp_c", "val_oe_miou", "val_lp_median_px")})
                        for v in ("gate", "gate_gap") for p in sorted((work / "runs").glob(f"fold*/{v}_s0/history.csv"))])
    write(fit, out, "pooled_head_diagnostics.csv")


def detector_metrics(d):
    e = d.error_px.to_numpy()
    detected = np.isfinite(e)
    return dict(n=len(d), coverage=detected.mean(), detected_median_px=np.median(e[detected]),
                detected_mean_px=e[detected].mean(), detected_pdr5=(e[detected] <= 5).mean(),
                pdr5=(e <= 5).mean(), pdr10=(e <= 10).mean(), pdr15=(e <= 15).mean(),
                failure20=1-(e <= 20).mean())


def localization(work, out):
    all_neural = {}
    neural = {}
    external = {}
    for variant in (("gate", "mean", "frame", "gate_pseudo", "gate_lpw", "gate_gap") + CLASSICAL):
        d = collect(work, variant, "test_lpw.csv")
        if d.groupby("seed").size().ne(130850).any() or d.subject.nunique() != 22:
            raise ValueError(f"Incomplete LPW evaluation: {variant}")
        if variant in CLASSICAL:
            flag = d.detected.astype(bool) if "detected" in d else np.isfinite(d.px) & np.isfinite(d.py) & d.err_reg_px.lt(10000)
            external[variant] = d.assign(error_px=d.err_reg_px.where(flag))
        else:
            neural[variant] = d.assign(error_px=d.err_reg_px)
    groups = [(v, d) for v, d in external.items()]
    sampling = out / "pure_sampling_predictions.csv.gz"
    if sampling.exists():
        new = pd.read_csv(sampling, dtype={"subject": str, "video": str})
        for mode, table in new.groupby("mode"):
            if set(table.i) != set(external["pure"].i) or table.i.duplicated().any():
                raise ValueError(f"Sampling {mode}: row mismatch against frozen native frame ids")
            groups.append((mode, table.assign(seed=0)))

    description = []
    subjects = []
    for v, d in groups + list(neural.items()):
        by_seed = pd.DataFrame([detector_metrics(h) for _, h in d.groupby("seed")])
        subject = pd.DataFrame([dict(subject=s, seed=int(k), **detector_metrics(h))
                                for (s, k), h in d.groupby(["subject", "seed"])])
        subject["variant"] = v
        subjects.append(subject)
        desc = by_seed.mean().to_dict()
        desc.update(variant=v, seeds=len(by_seed), macro_pdr5=subject.groupby("subject").pdr5.mean().mean(),
                    macro_median_detected=subject.groupby("subject").detected_median_px.mean().mean())
        if "used_crop" in d:
            desc["fraction_cropped"] = d.used_crop.mean()
        description.append(desc)
    write(pd.DataFrame(description), out, "detector_sampling_summary.csv")
    write(pd.concat(subjects, ignore_index=True), out, "detector_sampling_by_subject.csv")

    paired = []
    participant = []
    ref = neural["gate"]
    for v, d in groups:
        target = d.set_index("i").error_px.rename("classical_error")
        merged = ref.join(target, on="i", validate="many_to_one")
        for (s, k), h in merged.groupby(["subject", "seed"]):
            found = h.classical_error.notna()
            e = h.loc[found, "classical_error"].to_numpy()
            n = h.loc[found, "error_px"].to_numpy()
            obs = dict(comparator=v, subject=s, seed=k, detector_coverage=found.mean(),
                       gate_median_common=np.median(n), other_median_common=np.median(e),
                       median_common=np.median(n) - np.median(e),
                       pdr5_pp=100*(h.error_px.le(5).mean() - h.classical_error.le(5).mean()),
                       failure20_pp=100*(h.classical_error.le(20).mean()-h.error_px.le(20).mean()))
            for cap in (20, 40, 80):
                gate = np.minimum(cap, h.error_px).mean()
                other = h.classical_error.fillna(cap).clip(upper=cap).mean()
                obs[f"bounded{cap}_px"] = gate - other
            participant.append(obs)
        unit = pd.DataFrame([x for x in participant if x["comparator"] == v]).groupby("subject").mean(numeric_only=True)
        for k in ("median_common", "pdr5_pp", "failure20_pp", "bounded20_px", "bounded40_px", "bounded80_px"):
            a = unit[k].to_numpy()
            wins = int((a > 0).sum()) if k == "pdr5_pp" else int((a < 0).sum())
            paired.append(dict(comparator=v, endpoint=k, gate_wins=wins, other_wins=int(np.count_nonzero(a))-wins,
                               ties=(a == 0).sum(), **stats(a)))
    write(pd.DataFrame(participant), out, "detector_common_frames_by_subject.csv")
    write(pd.DataFrame(paired), out, "detector_common_frames_pairs.csv")

    for variant in NEURAL:
        d = neural.get(variant)
        if d is None:
            d = collect(work, variant, "test_lpw.csv").assign(error_px=lambda x: x.err_reg_px)
        rows = d.assign(pdr5=d.error_px.le(5)).groupby(["seed", "subject"]).agg(
            median_px=("error_px", "median"), pdr5=("pdr5", "mean"))
        all_neural[variant] = rows
    results = []
    comparison_order = [v for v in NEURAL if v != "gate"]
    for endpoint in ("median_px", "pdr5"):
        for scheme in ("all_available_seeds", "seed0_matched"):
            for v in comparison_order:
                a, b = all_neural["gate"], all_neural[v]
                if scheme == "seed0_matched":
                    a, b = a.loc[0], b.loc[0]
                else:
                    a, b = a.groupby("subject").mean(), b.groupby("subject").mean()
                x, y = a[endpoint].align(b[endpoint], join="inner")
                unit = x-y
                results.append(dict(comparator=v, endpoint=endpoint, scheme=scheme,
                                    ref=x.mean(), comp=y.mean(), **stats(unit)))
            for row, p in zip(results[-len(comparison_order):], holm([r["p"] for r in results[-len(comparison_order):]])):
                row["p_holm"] = p
    write(pd.DataFrame(results), out, "lpw_neural_grouped.csv")


def projection(out):
    angle = np.arange(0, 61, 5)
    cosine = np.cos(np.deg2rad(angle))
    diameter = 4.0
    # Orthographic circular disk under tilt; both lengths in arbitrary image units.
    d_equivalent = diameter * np.sqrt(cosine)
    iris_equivalent = 12. * np.sqrt(cosine)
    write(pd.DataFrame(dict(degrees=angle, fixed_diameter=diameter, projected_axis_major=diameter,
                            projected_axis_minor=diameter*cosine, projected_equivalent=d_equivalent,
                            baseline_relative_percent=100*(d_equivalent/diameter-1),
                            ratio_coprojecting_iris=d_equivalent/iris_equivalent,
                            ratio_fixed_width=d_equivalent/12.)), out, "fixed_diameter_projection.csv")


def inference(work, out):
    path = out / "inference_predictions.csv.gz"
    if not path.exists():
        return
    d = pd.read_csv(path, dtype={"subject": str, "video": str})
    if d.subject.nunique() != 22 or d[["variant", "condition", "idx"]].duplicated().any():
        raise ValueError("Incomplete or duplicate revision inference sample")
    ref = d[d.condition.eq("clean")].copy()
    records = []
    pdr_clean_by_sub = {}
    for variant in ref.variant.unique():
        baseline = ref[ref.variant.eq(variant)].set_index("idx")
        original = collect(work, variant, "test_lpw.csv")
        compare = original[original.seed.eq(0)].set_index("i").loc[baseline.index]
        delta = np.hypot(compare.px-baseline.pred_x, compare.py-baseline.pred_y)
        records.append(dict(variant=variant, frames=len(compare), max_delta_px=delta.max(),
                            median_delta_px=delta.median()))
        if delta.max() > .5:
            raise ValueError(f"Replayed {variant} has a coordinate mismatch: {delta.max():.3f} px")
        pdr_clean_by_sub[variant] = baseline.groupby("subject").head_error_px.median()
    write(pd.DataFrame(records), out, "inference_parity.csv")

    result = []
    subjects = []
    for (name, condition), h in d.groupby(["variant", "condition"], sort=False):
        errors = h.head_error_px
        individual = h.groupby("subject").agg(med=("head_error_px", "median"),
                                               mean_gate=("gate_mean", "mean"))
        individual["change"] = individual.med - pdr_clean_by_sub[name]
        individual["variant"] = name
        individual["condition"] = condition
        subjects.append(individual.reset_index())
        lo, hi = bootstrap(individual.change)
        result.append(dict(variant=name, condition=condition, n=len(h), median_px=errors.median(),
                           pdr5=errors.le(5).mean(), participant_mean_delta_px=individual.change.mean(),
                           delta_ci_low=lo, delta_ci_high=hi, gate_mean=h.gate_mean.mean(),
                           gate_p10=h.gate_mean.quantile(.1), gate_p90=h.gate_mean.quantile(.9)))
    write(pd.DataFrame(result), out, "inference_summary.csv")
    write(pd.concat(subjects, ignore_index=True), out, "inference_by_subject.csv")

    gates = ref[ref.variant.eq("gate")].sort_values("idx").copy()
    native = collect(work, "pure", "test_lpw.csv").set_index("i").loc[gates.idx]
    gates["pure_confidence"] = native.conf.to_numpy()
    gates["pure_detected"] = native.detected.astype(bool).to_numpy()
    gates["pure_error"] = native.err_reg_px.where(native.detected.astype(bool)).to_numpy()
    rows = []
    for arm, error, score in (("gate_disagreement", "head_error_px", "disagreement_px"),
                              ("pure_confidence", "pure_error", "pure_confidence")):
        candidates = gates[gates[score].notna() & gates[error].notna()].copy()
        order = candidates.sort_values(score, ascending=(arm == "gate_disagreement"), kind="stable")
        limits = [("full_available", len(order))]
        if arm == "gate_disagreement":
            limits.append(("all_output", len(gates)))
        limits.extend((f"coverage_{int(100*f)}", int(np.floor(f*len(gates)))) for f in (.95, .90, .80, .60))
        for label, n in limits:
            if n > len(order) and label != "all_output":
                continue
            cutoff = order.iloc[n-1][score] if n <= len(order) else np.nan
            if label == "all_output":
                chosen = gates
            elif arm == "pure_confidence" and label.startswith("coverage"):
                # Whole tied groups prevent arbitrary score ordering deciding results.
                chosen = order[order[score].ge(cutoff)]
            else:
                chosen = order.head(n)
            actual = len(chosen)
            e = chosen[error]
            rows.append(dict(arm=arm, point=label, accepted=actual, total=len(gates), coverage=actual/len(gates),
                             median_error_px=e.median(), large_error_fraction=e.gt(20).mean(),
                             end_to_end_pdr5=e.le(5).sum()/len(gates), score_threshold=cutoff))
    write(pd.DataFrame(rows), out, "selective_localization.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--section", choices=["all", "base", "localization", "inference"], default="all")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.section in ("base", "all"):
        grouping(args.work, args.output)
        checkpoint(args.work, args.output)
        projection(args.output)
    if args.section in ("base", "all", "localization"):
        localization(args.work, args.output)
    if args.section in ("inference", "all"):
        inference(args.work, args.output)


if __name__ == "__main__":
    main()
