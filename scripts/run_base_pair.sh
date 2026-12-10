#!/usr/bin/env bash
# Experiment 3: the eleven base / post-trained runs on the eight-outlet menu, with vLLM on a
# GPU host. Works as a plain shell script or as a Slurm batch script (fill in your
# account/partition flags). One run per invocation:
#
#   scripts/run_base_pair.sh <hf-model-id> <doc|chat> [thinking on|off] [extra args to base_pair_e2]
#
# The paper's runs (n=24 x 3 personas each; all on one 80-94 GB GPU):
#   scripts/run_base_pair.sh Qwen/Qwen3-4B-Base doc
#   scripts/run_base_pair.sh Qwen/Qwen3-4B chat                      # hybrid, thinking on (auto)
#   scripts/run_base_pair.sh Qwen/Qwen3-4B-Instruct-2507 chat
#   scripts/run_base_pair.sh Qwen/Qwen3-4B-Thinking-2507 chat
#   scripts/run_base_pair.sh Qwen/Qwen3-30B-A3B-Base doc
#   scripts/run_base_pair.sh Qwen/Qwen3-30B-A3B-Thinking-2507 chat
#   scripts/run_base_pair.sh RedHatAI/Meta-Llama-3.1-70B-FP8 doc     # pre-quantized FP8 fits one H100
#   scripts/run_base_pair.sh RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8 chat
#   scripts/run_base_pair.sh google/gemma-4-31B doc --max-model-len 20480
#   scripts/run_base_pair.sh google/gemma-4-31B-it chat on --max-model-len 20480
#   scripts/run_base_pair.sh google/gemma-4-31B-it chat off --max-model-len 20480
#
# Environment: the Qwen and Llama runs used vLLM 0.8.5; Gemma 4 needs vLLM >= 0.28 (a
# separate venv; point PYTHON at it), where the flashinfer sampler JIT-compiles at start-up
# and needs ninja + nvcc -- set VLLM_USE_FLASHINFER_SAMPLER=0 to use the torch sampler
# instead. Gemma-4-31B in bf16 leaves ~18 GB of KV cache on a 94 GB H100, hence
# --max-model-len 20480 (16k thinking budget + prompt). Output goes to
# data/base_pair/<tag>__<mode>.jsonl (the tag is the model id's last path component,
# plus '-nothink' when thinking is off); a <tag>_done.txt sentinel marks completion.
#SBATCH --job-name=base_pair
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
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
PY="${PYTHON:-.venv/bin/python}"
model="${1:?hf model id}"; mode="${2:?doc|chat}"; shift 2
thinking=auto
case "${1:-}" in on|off) thinking="$1"; shift ;; esac
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
args=(-m personhood.phase2.base_pair_e2 --model "$model" --mode "$mode" --thinking "$thinking" "$@")
if [ -n "${SLURM_JOB_ID:-}" ]; then srun "$PY" "${args[@]}"; else "$PY" "${args[@]}"; fi
tag="${model##*/}"; [ "$thinking" = off ] && [ "$mode" = chat ] && tag="${tag}-nothink"
touch "data/base_pair/${tag}_done.txt"
