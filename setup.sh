#!/usr/bin/env bash
# One-time setup for macOS on Apple Silicon. Run from the project folder:  ./setup.sh
set -euo pipefail
cd "$(dirname "$0")"

echo "==> Checking this Mac"
if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "This needs a Mac with Apple Silicon (M1/M2/M3/M4). Found: $(uname -s) $(uname -m)"
  echo "If you're on Apple Silicon but see x86_64, your Terminal is running under Rosetta. Turn that off and retry."
  exit 1
fi
RAM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
CHIP=$(sysctl -n machdep.cpu.brand_string)
echo "    $CHIP, ${RAM_GB} GB RAM"

ENV_NAME="ddeval"
if command -v conda >/dev/null 2>&1; then
  echo "==> Creating conda env '$ENV_NAME' (Python 3.11)"
  set +u  # conda's shell scripts reference unset variables
  eval "$(conda shell.bash hook)"
  if ! conda env list | grep -q "^${ENV_NAME} "; then
    conda create -y -n "$ENV_NAME" python=3.11 >/dev/null
  fi
  conda activate "$ENV_NAME"
  set -u
  ACTIVATE="conda activate $ENV_NAME"
else
  PY=$(command -v python3.12 || command -v python3.11 || command -v python3.10 || true)
  if [[ -z "$PY" ]]; then
    echo "Need Python 3.10+. Install it with:  brew install python@3.11   (or install Miniconda)"
    exit 1
  fi
  echo "==> Creating virtual env .venv with $PY"
  "$PY" -m venv .venv
  source .venv/bin/activate
  ACTIVATE="source .venv/bin/activate"
fi

PY_ARCH=$(python -c "import platform; print(platform.machine())")
if [[ "$PY_ARCH" != "arm64" ]]; then
  echo "Your Python is $PY_ARCH, but MLX needs a native arm64 Python. Install an arm64 Miniconda and retry."
  exit 1
fi

echo "==> Installing packages"
python -m pip install --upgrade pip -q
python -m pip install -r requirements.txt -q

echo "==> Running tests (no model needed)"
python -m pytest -q

echo "==> Checking MLX can see the GPU"
python - <<'PY'
import mlx.core as mx
a = mx.random.normal((1024, 1024))
mx.eval(a @ a)
print("    MLX OK, default device:", mx.default_device())
PY

if (( RAM_GB <= 8 )); then
  MODEL="mlx-community/Qwen2.5-1.5B-Instruct-4bit"
else
  MODEL="mlx-community/Qwen2.5-3B-Instruct-4bit"
fi
echo "$MODEL" > .default_model

cat <<EOF

All set. Suggested model for ${RAM_GB} GB RAM: $MODEL
(The first run downloads it from Hugging Face, about 1 to 2 GB.)

Next, in this Terminal:
  $ACTIVATE
  python -m ddeval ask --model $MODEL "How do I call async functions in parallel?"
  python -m ddeval eval --model $MODEL --limit 5 --tag smoke
EOF
