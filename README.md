# NeuroSight Pupil

Applied Sciences manuscript **applsci-4742815**  
Benchmarking Eye Segmentation and Pupil Center Localization under Heterogeneous Supervision  
Revision dated 5 December 2026

The review records preserve the 136 trained configuration/fold/seed combinations and four classical detector configurations with their held-out predictions. Source-code fingerprints and SHA-256 checksums are included. Each of the two portable graphs uses a fold-0, seed-0 checkpoint. Fold IDs in the files run from 0 to 3.

| Item | Contents |
| --- | --- |
| `benchmark_records.zip` | Frozen folds, frame/sequence inventories, a numeric matrix of sequence appearance correlations, validation histories, per-frame center and segmentation outcomes, ellipse summaries and historical result tables |
| `code/` | Current benchmark runner and standalone scripts for the revision diagnostics, figures and LaTeX tables |
| `archived_source/` | Recovered benchmark source copies and runners retained for provenance |
| `analysis/` | Revision summaries, participant-level comparisons, threshold membership, diagnostics and the numeric outputs of the new tests |
| `portable/` | Single-frame and gated ONNX exports, clip manifest, parity record and the two matching source checkpoints |
| `source_figure/` | Submitted overview, retained to reproduce the example thumbnails in its revised version |

The archives contain model outputs and derived verification records. The raw eye videos, human segmentation masks and derived image arrays remain under the dataset providers' access terms. LPW subject numbers and OpenEDS2020 sequence labels are identifiers native to the public/controlled dataset releases. Full historical training checkpoints are retained in the author's benchmark directory. Only the two checkpoints used for the supplied portable export verification are packaged.

## Download the reproducibility package

The source code and revision scripts are in this GitHub repository. The [NeuroSight folder on Google Drive](https://drive.google.com/drive/folders/18jJ5nJd2f-VmVOlHWCa5vT6Wm8hXtkEW?usp=sharing) hosts `applsci-4742815_Review_Reproducibility.zip` (266 MB). The ZIP includes `benchmark_records.zip` with the frozen folds and held-out predictions, the revision analysis outputs, and the portable model exports.

Download the ZIP from Google Drive and extract it into a new directory before running the examples below. Verify the archive against the SHA-256 checksum in [`RELEASE_SHA256SUMS.txt`](RELEASE_SHA256SUMS.txt).

## Audit tables without training

Unpack the frozen benchmark into a new directory and run the revision analysis in the pinned environment. The archived score audit uses recorded validation values. The grouping audit uses the supplied sequence-correlation matrix when regenerating from thumbnails is unnecessary. Rotation and diameter in this package remain image-space quantities.

```sh
python prepare_frozen_data.py --destination benchmark
python code/revision_statistics.py --work benchmark --output analysis --section all
```

Use a fresh copy of the packaged `analysis` directory if retaining the distributed tables exactly. The statistics command reads `pure_sampling_predictions.csv.gz`, `inference_predictions.csv.gz` and other saved results from that directory. It rewrites the derived summary CSVs in place.

Historical outputs are preserved verbatim. Historical LPW files use 10,000 as a numeric sentinel where classical detection failed. The revision uses explicit detection flags or valid coordinates to exclude such records from conditional localization errors, while counting a miss in end-to-end PDR. The per-video archive is descriptive. The stand-alone pre-revision summaries retain historical conventions and should not be substituted for the revision tables.

```sh
python code/revision_tables.py --baseline benchmark/results --analysis analysis \
  --portable portable --output generated_manuscript_tables
python code/revision_figures.py --work benchmark --analysis analysis \
  --original-overview source_figure/submitted_overview.pdf --output generated_figures
```

## Recompute the detector and replay diagnostics

Place the licensed/raw data under a directory with the original relative layout (`LPW/<participant>/*.avi` and `OpenEDS/openEDS/openEDS/S_*/`), or pass the downloaded dataset root in an absolute path.

For direct replay of the original models, use the author's complete benchmark work directory. Its `runs/fold*/` directories contain the archived model weights. Since the full LPW image memmap may be large or unavailable, the revision replay creates a compact, deterministic clip cache from the source recordings. It uses the original frozen file IDs and test assignments. The ONNX evaluation uses its frozen manifest and the source OpenEDS2020 image cache.

```sh
python code/revision_detector.py --work BENCHMARK_WORK --data-root DATASET_ROOT \
  --output analysis --workers 6
python code/revision_inference.py prepare --work BENCHMARK_WORK --data-root DATASET_ROOT \
  --cache replay_cache
python code/revision_inference.py evaluate --work BENCHMARK_WORK --cache replay_cache \
  --output analysis --device cpu --threads 6
python code/revision_regression.py --work BENCHMARK_WORK --cache replay_cache --output analysis
python code/revision_onnx.py --work BENCHMARK_WORK --cache replay_cache --output portable --threads 3
```

Obtain the PyPupilEXT wheel from the upstream v0.0.1-beta release using the included setup script. The tested wheel's exact filename and checksum are in `derived_metadata/PyPupilEXT_wheel_provenance.txt`. The detector bindings ran in Python 3.10.22 with PyPupilEXT 0.0.1, OpenCV 4.10.0, NumPy 1.26.4 and pandas 2.2.2. The sampling/analysis runtime used Python 3.10.18, PyTorch 2.13.0, OpenCV 4.11.0, NumPy 1.26.4, pandas 2.3.3, SciPy 1.11.4 and scikit-learn 1.3.2. The export/parity run used PyTorch 2.13.0, ONNX 1.21.0 and ONNX Runtime 1.26.0. The MacBook Pro has an Apple M4 Max (12 performance and four efficiency cores), integrated GPU and 64 GB unified memory. The revision used macOS 15.6, build 24G84. ONNX graphs use opset 17, batch 1 and a static clip length per graph. Normalize grayscale input as `float32 / 127.5 - 1`. A compatible OpenCV/PyTorch setup can regenerate the original cache from legally obtained datasets. Retain the exact `folds.json` from the package.

The revision CLI uses 6,000 training steps by default. Set `--variant`, `--fold` and `--seed` explicitly when repeating an original training. The archived code contains historical parser defaults. The exact per-run historical source cannot be reconstructed beyond the recovered snapshots, logs and checkpoint configuration. The released checksums identify the source and artifacts used in this revision.

RITnet's architecture is adapted from the MIT-licensed implementation by Chaudhary and collaborators. PyPupilEXT wraps EyeRecToo detector implementations and is subject to its upstream distribution terms.
