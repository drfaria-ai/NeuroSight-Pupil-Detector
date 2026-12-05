#!/bin/bash
# Leakage-controlled benchmark, full run on the Mac (Apple-silicon GPU via PyTorch MPS).
# Resume-safe: re-running skips every training run that already finished.
#
#   cd ~/Downloads/NeuroSight/benchmark_v12
#   conda activate emoenv            # or any Python with torch >= 2.1
#   bash run_all.sh                  # everything (phases 0-4)
#   PHASES="4" bash run_all.sh       # only re-compute statistics, tables and figures
#
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
DATA=${DATA:-$HOME/Downloads/NeuroSight/legacy_original}
WORK=${WORK:-$HOME/Downloads/NeuroSight/benchmark_v12/work}
STEPS=${STEPS:-6000}
BATCH=${BATCH:-16}
K=${K:-4}
PHASES=${PHASES:-"0 1 2 3 4"}
A="--data_root $DATA --work $WORK"
mkdir -p "$WORK/logs"
LOG="$WORK/logs/run_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
CAF=""; command -v caffeinate >/dev/null && CAF="caffeinate -is"   # keep the Mac awake

$PY - <<'EOF'
import importlib.util, sys
miss = [m for m in ["torch", "cv2", "pandas", "scipy", "matplotlib"] if importlib.util.find_spec(m) is None]
if miss:
    sys.exit("Missing packages: " + " ".join(miss) + "\nInstall with: pip install torch opencv-python pandas scipy matplotlib")
import torch; print("torch", torch.__version__, "| MPS available:", torch.backends.mps.is_available())
EOF

train () {  # fold variant seed
  $CAF $PY ns_bench.py train $A --fold "$1" --variant "$2" --seed "$3" --steps "$STEPS" --batch "$BATCH"
}

for P in $PHASES; do
  case $P in
  0) echo "== Phase 0: inventory, deduplication, grouped folds, cache, timing"
     $PY ns_bench.py inventory $A
     $PY ns_bench.py splits $A --nfolds "$K"
     $PY ns_bench.py cache $A
     $PY ns_bench.py timing $A --steps "$STEPS" --batch "$BATCH" ;;
  1) echo "== Phase 1: core comparisons, every fold, seed 0"
     for f in $(seq 0 $((K-1))); do
       for v in gate frame mean gate_cons gate_human gate_pseudo gate_gap; do train "$f" "$v" 0; done
     done ;;
  2) echo "== Phase 2: training-seed variability (seeds 1, 2) for the fusion comparison"
     for s in 1 2; do for f in $(seq 0 $((K-1))); do
       for v in gate frame mean; do train "$f" "$v" "$s"; done
     done; done ;;
  3) echo "== Phase 3: source, clip-length and causal ablations"
     for f in $(seq 0 $((K-1))); do
       for v in gate_lpw gate_openeds gate_T3 gate_causal; do train "$f" "$v" 0; done
     done ;;
  5) echo "== Phase 5: RITnet baselines (original segmentation-only task, and RITnet backbone with our heads), seeds 0-2"
     for s in 0 1 2; do for f in $(seq 0 $((K-1))); do
       for v in ritnet ritnet_mt; do train "$f" "$v" "$s"; done
     done; done ;;
  6) echo "== Phase 6: evaluate new runs, deployment, statistics, figures (no robustness re-run)"
     $CAF $PY ns_bench.py eval $A
     $PY ns_bench.py stats $A
     $PY ns_bench.py plots $A --fold 0 ;;
  4) echo "== Phase 4: evaluation, classical baseline, robustness, deployment, statistics, figures"
     $CAF $PY ns_bench.py eval $A
     $PY ns_bench.py classic $A
     $CAF $PY ns_bench.py robust $A --fold 0
     $PY ns_bench.py deploy $A --fold 0
     $PY ns_bench.py stats $A
     $PY ns_bench.py plots $A --fold 0 ;;
  esac
done
echo "== done. Results: $WORK/results  tables: $WORK/tables  figures: $WORK/figures  log: $LOG"
