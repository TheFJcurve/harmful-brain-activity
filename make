#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

COMPETITION=hms-harmful-brain-activity-classification
ZIP="$COMPETITION.zip"

if [ -d .venv ]; then
    VENV=.venv
else
    VENV=venv
    if [ ! -d "$VENV" ]; then
        PYTHON="${PYTHON:-$(command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3 || command -v python || true)}"
        [ -n "$PYTHON" ] || { echo "No Python found; set PYTHON=/path/to/python3.12" >&2; exit 1; }
        "$PYTHON" -m venv "$VENV"
    fi
fi

source "$VENV/bin/activate" 2>/dev/null || source "$VENV/Scripts/activate"

if ! python -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 12))'; then
    echo "$VENV uses $(python -V); this project needs Python 3.10-3.12. Delete $VENV and rerun (e.g. PYTHON=python3.12 ./make)." >&2
    exit 1
fi

pip -q install -r requirements.txt

[ ! -f ~/.kaggle/kaggle.json ] || chmod 600 ~/.kaggle/kaggle.json

if [ -f data/.complete ]; then
    echo "data/ already extracted, skipping download"
else
    [ -f "$ZIP" ] || kaggle competitions download -c "$COMPETITION"
    mkdir -p data
    unzip -q -o "$ZIP" -d data || { rm -f "$ZIP"; echo "Removed corrupt $ZIP; rerun ./make" >&2; exit 1; }
    touch data/.complete
fi

if [ "${1:-}" == "-r" ]; then
    rm -f "$ZIP"
fi
