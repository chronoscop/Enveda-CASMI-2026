#!/usr/bin/env bash
# Download the competition files into $CASMI_DATA_DIR (default: <repo>/data/raw)
# and verify train.parquet against the reviewed data contract.
# Needs kaggle.json in $KAGGLE_CONFIG_DIR and the competition rules accepted on kaggle.com.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${CASMI_DATA_DIR:-$REPO/data/raw}"
COMP="enveda-CASMI26-molecule-id-mass-spectra"
mkdir -p "$DEST"

if [ -f "$DEST/train.parquet" ] && [ -f "$DEST/test.parquet" ] && [ -f "$DEST/sample_submission.csv" ]; then
    echo "Competition files already in $DEST"
else
    kaggle competitions download -c "$COMP" -p "$DEST"
    python -m zipfile -e "$DEST/$COMP.zip" "$DEST"
    rm -f "$DEST/$COMP.zip"
fi

echo "9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98  $DEST/train.parquet" | sha256sum -c -
ls -la "$DEST"
