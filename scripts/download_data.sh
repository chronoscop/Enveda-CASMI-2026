#!/usr/bin/env bash
# Download the competition files and verify train.parquet against the reviewed data contract.
#
#   bash scripts/download_data.sh [data_dir]      # default: $CASMI_DATA_DIR or <repo>/data/raw
#
# Creates a small tool venv (.venv-kaggle-tools, kaggle==2.2.4 + six) and checks Kaggle
# authentication. When a login is needed it prints a browser authorization link: open it,
# sign in, and paste the verification code back. The account must have accepted the
# competition rules on kaggle.com.
set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
DEST="${1:-${CASMI_DATA_DIR:-$REPO/data/raw}}"
COMP="enveda-CASMI26-molecule-id-mass-spectra"
TRAIN_SHA256="9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98"
TOOLS="$REPO/.venv-kaggle-tools"
PY="$TOOLS/bin/python"
KAGGLE="$TOOLS/bin/kaggle"
mkdir -p "$DEST"

if [[ -f "$DEST/train.parquet" && -f "$DEST/test.parquet" && -f "$DEST/sample_submission.csv" ]]; then
  echo "Competition files already in $DEST"
else
  if [[ ! -x "$PY" ]]; then
    python3 -m venv "$TOOLS"
  fi
  if ! "$PY" -c 'from importlib.metadata import version; assert version("kaggle") == "2.2.4"' >/dev/null 2>&1; then
    "$PY" -m pip install --quiet 'kaggle==2.2.4' six
  fi
  # A command that needs a valid login but not competition access. Kaggle 2.2.4's
  # login exits 1 when credentials already exist, so probe first.
  if "$KAGGLE" competitions list -s "$COMP" >/dev/null 2>&1; then
    echo "Kaggle authentication is ready; continuing with saved credentials."
  else
    # A legacy key (kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY) takes precedence over
    # OAuth credentials, so a stale one would shadow a fresh browser login.
    LEGACY="${KAGGLE_CONFIG_DIR:-$HOME/.kaggle}/kaggle.json"
    if [[ -f "$LEGACY" || -n "${KAGGLE_KEY:-}" ]]; then
      echo "Kaggle rejected the legacy API key in $LEGACY or KAGGLE_KEY." >&2
      echo "Remove it (or unset KAGGLE_USERNAME/KAGGLE_KEY) and rerun to log in through the browser." >&2
      exit 1
    fi
    "$KAGGLE" auth login --no-launch-browser --force
    "$KAGGLE" competitions list -s "$COMP" >/dev/null
  fi
  "$KAGGLE" competitions download -c "$COMP" -p "$DEST"
  "$PY" -m zipfile -e "$DEST/$COMP.zip" "$DEST"
  rm -f "$DEST/$COMP.zip"
fi

echo "$TRAIN_SHA256  $DEST/train.parquet" | sha256sum -c -
ls -la "$DEST"
