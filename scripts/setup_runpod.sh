#!/usr/bin/env bash
# Environment setup on a RunPod pod. Idempotent: run it again after every pod restart.
# Persistent state lives on the network volume (/workspace); the container disk is disposable.
#
#   bash scripts/setup_runpod.sh && source /workspace/env.sh
set -euo pipefail

WS="/workspace"   # network volume: venv, secrets, caches; the repo itself is cloned here too
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$REPO"/data/raw "$REPO"/artifacts "$REPO"/runs "$WS"/.secrets "$WS"/.cache
export UV_CACHE_DIR="$WS/.cache/uv"

# uv lives on the container disk; reinstalling it takes seconds.
if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

# Python 3.13 venv on the volume (same Python as the Kaggle image), pinned packages.
if [ ! -x "$WS/venv/bin/python" ]; then
    uv venv --python 3.13 "$WS/venv"
fi
# shellcheck disable=SC1091
source "$WS/venv/bin/activate"
uv pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128
uv pip install -e "$REPO[dev,ranker,search,kaggle]"

# Secrets stay on the volume, never in git: put kaggle.json in $WS/.secrets/.
[ -f "$WS/.secrets/kaggle.json" ] && chmod 600 "$WS/.secrets/kaggle.json"

# Keep Claude Code settings/memory on the volume so they survive pod termination.
if [ -d "$HOME/.claude" ] && [ ! -L "$HOME/.claude" ] && [ ! -e "$WS/.claude" ]; then
    mv "$HOME/.claude" "$WS/.claude"
fi
if [ -e "$WS/.claude" ] && [ ! -e "$HOME/.claude" ]; then
    ln -s "$WS/.claude" "$HOME/.claude"
fi

cat > "$WS/env.sh" <<EOF
export KAGGLE_CONFIG_DIR="$WS/.secrets"
export UV_CACHE_DIR="$WS/.cache/uv"
export PATH="\$HOME/.local/bin:\$PATH"
source "$WS/venv/bin/activate"
cd "$REPO"
EOF
grep -qs "source $WS/env.sh" "$HOME/.bashrc" || echo "source $WS/env.sh" >> "$HOME/.bashrc"

python - <<'EOF'
import torch, rdkit
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU",
      "| rdkit", rdkit.__version__)
EOF
echo "Setup done. New shells load $WS/env.sh automatically."
