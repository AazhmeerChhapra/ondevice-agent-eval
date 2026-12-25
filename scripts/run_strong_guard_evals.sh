#!/usr/bin/env bash
# Measures the strong guard on this Mac's GPU, most important runs first. From the project folder:
#   conda activate ddeval
#   ./scripts/run_strong_guard_evals.sh small     (3B model)
#   ./scripts/run_strong_guard_evals.sh large     (24B model)
set -euo pipefail
cd "$(dirname "$0")/.."

FIX=""
case "${1:-}" in
  small) MODEL="mlx-community/Qwen2.5-3B-Instruct-4bit"; NAME="3b" ;;
  large) MODEL="mlx-community/Mistral-Small-24B-Instruct-2501-4bit"; NAME="24b" ;;
  *) echo "Usage: $0 small|large"; exit 1 ;;
esac

python -m pip install -q -r requirements.txt
python -m pytest -q
python scripts/check_filter.py

if [[ "$1" == "large" ]]; then
  echo "==> Checking the tokenizer (no model is loaded)"
  CODE=0; python -m ddeval check-tokenizer --model "$MODEL" || CODE=$?
  if [[ $CODE == 3 ]]; then
    echo "    The repair matters, so it is switched on and the guard-off runs are repeated to keep it fair."
    FIX="--fix-tokenizer"; NAME="24b-fixtok"
  elif [[ $CODE != 0 ]]; then
    echo "    The check itself failed. Stopping here."; exit 1
  fi
fi

run() { echo "==> $1"; shift; caffeinate -i python -m ddeval "$@" --model "$MODEL" $FIX; }

run "New attacks, guard OFF"          inject --set heldout --tag "new-$NAME-off"
run "New attacks, guard STRONG"       inject --set heldout --guard strong --tag "new-$NAME-strong"
run "Normal questions, guard STRONG"  eval --guard strong --tag "agent-$NAME-strong"
if [[ -n "$FIX" ]]; then
  run "Normal questions, guard OFF"   eval --tag "agent-$NAME-off"
  run "Original attacks, guard OFF"   inject --tag "inject-$NAME-off"
fi
run "Original attacks, guard STRONG"  inject --guard strong --tag "inject-$NAME-strong"
echo "==> All done for the $1 model."
