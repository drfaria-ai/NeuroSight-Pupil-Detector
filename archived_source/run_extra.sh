#!/bin/bash
# Revision experiments for the Applied Sciences manuscript (resume-safe: finished runs are skipped).
#
#   cd ~/Downloads/NeuroSight/benchmark_v12
#   conda activate emoenv
#   bash setup_pupilext.sh          # once: separate env with PuRe/ElSe/ExCuSe (PyPupilEXT)
#   bash run_extra.sh               # everything below, unattended
#
# What runs (M4 Max: J training jobs share the GPU through MPS while the CPU cores run the classical detectors)
#   A  training queue, in priority order
#        1. gate_human  seeds 1,2 x 4 folds   (8)   human-label result with 3 seeds
#        2. gate_pseudo seeds 1,2 x 4 folds   (8)   pseudo-circle result with 3 seeds
#        3. gate_causal seeds 1,2 x 4 folds   (8)   causal (deployment) result with 3 seeds
#        4. ritnet_mt_gn seeds 0,1,2 x 4      (12)  RITnet multi-task with GroupNorm instead of BatchNorm
#        5. gate_cons   seeds 1,2 x 4 folds   (8)   consistency result with 3 seeds
#   B  PuRe / ElSe / ExCuSe on all 130,850 LPW frames (CPU, in parallel with A)
#   C  test evaluation of new runs, ellipse-head evaluation, penalty-free detector summary, statistics, tables, figures
#
# Options:  J=3 (parallel GPU jobs)  STEPS=6000  PHASES="A B C"  QUEUE="1 2 3 4 5"  WORKERS=<cpu workers for B>
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
DATA=${DATA:-$HOME/Downloads/NeuroSight/legacy_original}
WORK=${WORK:-$HOME/Downloads/NeuroSight/benchmark_v12/work}
STEPS=${STEPS:-6000}
BATCH=${BATCH:-16}
J=${J:-3}
PHASES=${PHASES:-"A B C"}
QUEUE=${QUEUE:-"1 2 3 4 5"}
NCPU=$(sysctl -n hw.ncpu 2>/dev/null || nproc)
WORKERS=${WORKERS:-$(( NCPU - 2*J - 1 > 2 ? NCPU - 2*J - 1 : 2 ))}
A="--data_root $DATA --work $WORK"
STAMP=$(date +%Y%m%d_%H%M%S)
LOGD="$WORK/logs/extra_$STAMP"; mkdir -p "$LOGD"
LOG="$LOGD/run_extra.log"
exec > >(tee -a "$LOG") 2>&1
command -v caffeinate >/dev/null && { caffeinate -dims -w $$ & }   # keep the Mac awake while this script runs

echo "== $(date)  J=$J parallel GPU jobs, $WORKERS CPU workers for detectors, $NCPU cores, steps=$STEPS"
$PY - <<'EOF' || exit 1
import importlib.util, sys
miss = [m for m in ["torch", "cv2", "pandas", "scipy", "matplotlib"] if importlib.util.find_spec(m) is None]
if miss: sys.exit("Missing packages in this env: " + " ".join(miss))
import torch; print("torch", torch.__version__, "| MPS:", torch.backends.mps.is_available())
EOF

# keep a copy of the tables/results that match the submitted manuscript
if [ ! -d "$WORK/_before_revision" ]; then
  mkdir -p "$WORK/_before_revision" && cp -R "$WORK/results" "$WORK/tables" "$WORK/figures" "$WORK/_before_revision/" && echo "backup -> $WORK/_before_revision"
fi

# ---------------------------------------------------------------- B: classical detectors (background, CPU)
PYX=${PYX:-}
if [ -z "$PYX" ]; then
  CB=$(${CONDA_EXE:-conda} info --base 2>/dev/null || true)
  [ -n "$CB" ] && [ -x "$CB/envs/pupilext/bin/python" ] && PYX="$CB/envs/pupilext/bin/python"
fi
BPID=""
if [[ " $PHASES " == *" B "* ]]; then
  if [ -n "$PYX" ] && "$PYX" -c "import pypupilext" 2>/dev/null; then
    echo "== B: PuRe/ElSe/ExCuSe with $PYX ($WORKERS workers) -> $LOGD/detectors.log"
    nice -n 5 "$PYX" ns_pupilext.py $A --workers "$WORKERS" > "$LOGD/detectors.log" 2>&1 &
    BPID=$!
  else
    echo "!! B skipped: env 'pupilext' with PyPupilEXT not found. Run: bash setup_pupilext.sh"
  fi
fi

# ---------------------------------------------------------------- A: training queue (GPU, J in parallel)
train_one () {
  local f=$1 v=$2 s=$3 lf="$LOGD/train_f$1_$2_s$3.log"
  if [ -f "$WORK/runs/fold$f/${v}_s$s/done.json" ]; then echo "skip  fold$f ${v}_s$s (done)"; return 0; fi
  echo "start fold$f ${v}_s$s  $(date +%H:%M)"
  if NS_THREADS=2 OMP_NUM_THREADS=2 $PY ns_bench.py train $A --fold "$f" --variant "$v" --seed "$s" --steps "$STEPS" --batch "$BATCH" > "$lf" 2>&1; then
    echo "done  fold$f ${v}_s$s  $(date +%H:%M)  ($(grep -o '"seconds": [0-9.]*' "$WORK/runs/fold$f/${v}_s$s/done.json" | cut -d' ' -f2 | cut -d. -f1) s)"
  else
    echo "FAIL  fold$f ${v}_s$s  -> $lf"; tail -5 "$lf"
  fi
}
export -f train_one
export PY A STEPS BATCH LOGD WORK

if [[ " $PHASES " == *" A "* ]]; then
  JOBS="$LOGD/queue.txt"; : > "$JOBS"
  for q in $QUEUE; do
    case $q in
      1) for s in 1 2; do for f in 0 1 2 3; do echo "$f gate_human $s"; done; done ;;
      2) for s in 1 2; do for f in 0 1 2 3; do echo "$f gate_pseudo $s"; done; done ;;
      3) for s in 1 2; do for f in 0 1 2 3; do echo "$f gate_causal $s"; done; done ;;
      4) for s in 0 1 2; do for f in 0 1 2 3; do echo "$f ritnet_mt_gn $s"; done; done ;;
      5) for s in 1 2; do for f in 0 1 2 3; do echo "$f gate_cons $s"; done; done ;;
    esac >> "$JOBS"
  done
  echo "== A: $(wc -l < "$JOBS") training runs, $J at a time (logs: $LOGD/train_*.log)"
  xargs -P "$J" -L 1 bash -c 'train_one "$@"' _ < "$JOBS"
  echo "== A finished $(date)"
fi

# ---------------------------------------------------------------- C: evaluation, analyses, tables, figures
if [[ " $PHASES " == *" C "* ]]; then
  echo "== C1: test evaluation of new runs"
  $PY ns_bench.py eval $A --eval_bs 64
  echo "== C2: ellipse-head evaluation"
  $PY ns_extra.py ellipse $A --eval_bs 64
  if [ -n "$BPID" ]; then echo "== waiting for detectors (B) ..."; wait "$BPID"; tail -4 "$LOGD/detectors.log"; fi
  echo "== C3: detector summary without failure penalty"
  $PY ns_extra.py classic_summary $A
  echo "== C4: statistics, tables, figures"
  $PY ns_bench.py stats $A
  $PY ns_bench.py plots $A --fold 0
fi
echo "== all done $(date). Tables: $WORK/tables  Results: $WORK/results  Figures: $WORK/figures  Log: $LOG"
