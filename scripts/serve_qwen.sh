#!/usr/bin/env bash
# Run one Qwen3-4B-Thinking-2507 arm with vLLM on a GPU host (one 80 GB GPU is ample;
# each arm took 5-40 min on an H100). Works as a plain shell script or as a Slurm batch
# script -- fill in the account/partition lines for your scheduler.
#
#   scripts/serve_qwen.sh allocation | allocation_ext | menu8 | survival [extra args]
#     allocation      Experiment 1 (GIVE / SELF / KEEP), samples 0-5  -> data/qwen_battery.jsonl
#     allocation_ext  Experiment 1, samples 6-11                      -> data/qwen_battery_ext.jsonl
#     menu8           eight-outlet menu (appendix)                    -> data/qwen_e2.jsonl
#     survival        Experiment 2 (tolls, nominal one-shot)          -> data/qwen_e3_enacted.jsonl
#   sbatch --gpus-per-node=1 --time=01:00:00 scripts/serve_qwen.sh survival --arms stoch --out data/qwen_e3_enacted_stoch.jsonl
#
# Setup (once): uv venv --python 3.10 && uv pip install -e ".[qwen]" ; pin the vLLM /
# transformers versions your CUDA driver supports. The model is pulled from the Hugging
# Face hub into $HF_HOME. The survival arm needs max_model_len 49152 (set in the module).
#SBATCH --job-name=qwen_personhood
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export PYTHONPATH=src
PY="${PYTHON:-.venv/bin/python}"
arm="${1:?allocation|allocation_ext|menu8|survival}"; shift || true
case "$arm" in
  allocation)     mod=personhood.phase2.qwen_battery;     out=data/qwen_battery.jsonl ;;
  allocation_ext) mod=personhood.phase2.qwen_battery_ext; out=data/qwen_battery_ext.jsonl ;;
  menu8)          mod=personhood.phase2.qwen_e2;          out=data/qwen_e2.jsonl ;;
  survival)       mod=personhood.phase2.qwen_e3_enacted;  out=data/qwen_e3_enacted.jsonl ;;
  *) echo "unknown arm: $arm" >&2; exit 2 ;;
esac
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
if [ -n "${SLURM_JOB_ID:-}" ]; then srun "$PY" -m "$mod" --out "$out" "$@"; else "$PY" -m "$mod" --out "$out" "$@"; fi
touch "${out%.jsonl}_done.txt"
