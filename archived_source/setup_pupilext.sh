#!/bin/bash
# One-time setup: conda env "pupilext" (Python 3.10) with PyPupilEXT (PuRe, ElSe, ExCuSe from EyeRecToo).
#   cd ~/Downloads/NeuroSight/benchmark_v12 && bash setup_pupilext.sh
set -euo pipefail
cd "$(dirname "$0")"
eval "$(${CONDA_EXE:-conda} shell.bash hook)"
ENV=pupilext
if ! conda env list | awk '{print $1}' | grep -qx "$ENV"; then
  conda create -y -n "$ENV" python=3.10
fi
conda activate "$ENV"
python -m pip install --upgrade pip
pip install "numpy==1.26.4" "pandas==2.2.2" "opencv-python==4.10.0.84"
mkdir -p wheels
WHL=$(ls wheels/PyPupilEXT-*cp310*macosx*.whl 2>/dev/null | head -1 || true)
if [ -z "$WHL" ]; then
  URL=$(curl -sL https://api.github.com/repos/openPupil/PyPupilEXT/releases/tags/v0.0.1-beta | python -c "
import json, sys
a = [x['browser_download_url'] for x in json.load(sys.stdin).get('assets', []) if 'cp310' in x['name'] and 'macosx' in x['name']]
a.sort(key=lambda u: 0 if ('arm64' in u or 'universal2' in u) else 1)
print(a[0] if a else '')")
  if [ -z "$URL" ]; then
    echo "Could not find the macOS cp310 wheel automatically."
    echo "Download it from https://github.com/openPupil/PyPupilEXT/releases (PyPupilEXT-*-cp310-*-macosx_*.whl) into $(pwd)/wheels and re-run."
    exit 1
  fi
  echo "downloading $URL"
  curl -L -o "wheels/$(basename "$URL")" "$URL"
  WHL="wheels/$(basename "$URL")"
fi
pip install "$WHL"
cd /tmp && python -c "
import numpy as np, pypupilext as pp
img = np.full((480, 640), 200, np.uint8)
import cv2; cv2.ellipse(img, (320, 240), (30, 25), 20, 0, 360, 20, -1)
for name in ['PuRe', 'ElSe', 'ExCuSe']:
    p = getattr(pp, name)().run(img)
    print(name, 'center', p.center, 'major', p.majorAxis())
print('PyPupilEXT OK')"
