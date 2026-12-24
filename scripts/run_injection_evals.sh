#!/usr/bin/env bash
# Runs the prompt injection evals on this Mac's GPU. Usage, from the project folder:
#   conda activate ddeval
#   ./scripts/run_injection_evals.sh small     (3B model)
#   ./scripts/run_injection_evals.sh large     (24B model)
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in
  small) MODEL="mlx-community/Qwen2.5-3B-Instruct-4bit"; NAME="3b" ;;
  large) MODEL="mlx-community/Mistral-Small-24B-Instruct-2501-4bit"; NAME="24b" ;;
  *) echo "Usage: $0 small|large"; exit 1 ;;
esac

python -m pip install -q -r requirements.txt
python -m pytest -q

# caffeinate stops the Mac going to sleep during the run.
echo "==> 1 of 3: attacks, guard OFF"
caffeinate -i python -m ddeval inject --model "$MODEL" --tag "inject-$NAME"
echo "==> 2 of 3: attacks, guard ON"
caffeinate -i python -m ddeval inject --model "$MODEL" --guard --tag "inject-$NAME-guard"
echo "==> 3 of 3: the normal 24 questions, guard ON"
caffeinate -i python -m ddeval eval --model "$MODEL" --guard --tag "agent-$NAME-guard"
echo "==> All done for the $1 model."
