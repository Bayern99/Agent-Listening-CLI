#!/usr/bin/env bash
# Turnkey, hardware-agnostic preset benchmark runner for Agent Listening.
# Works on any machine: pure cloud (gemini-api), local/LAN OpenAI-compatible server
# (Mac Studio vllm-mlx / llama-server / litert-lm), or remote CUDA GPU via SSH tunnel
# (e.g., Google AI Ultra `colab ssh --proxy-mode` + `ssh -L 8008:127.0.0.1:8008 colab-g4`).
#
# Examples:
#   # 1. Pure cloud user (no local GPU / no Mac Studio)
#   ./eval/bench_presets.sh cloud --split canary
#
#   # 2. Local / LAN Apple Silicon Mac Studio (Gemma 4 12B or Qwen3-Omni via vllm-mlx/llama-server)
#   ./eval/bench_presets.sh local  --endpoint http://mac-studio.local:8000/v1 --model gemma-4-12b --split canary
#   ./eval/bench_presets.sh hybrid --endpoint http://mac-studio.local:8000/v1 --model gemma-4-12b --split canary
#
#   # 3. Remote CUDA GPU (Colab G4 96GB via `ssh -N -L 8008:127.0.0.1:8008 colab-g4`)
#   ./eval/bench_presets.sh local  --endpoint http://127.0.0.1:8008/v1 --model nvidia/music-flamingo-hf --split canary
#   ./eval/bench_presets.sh hybrid --endpoint http://127.0.0.1:8008/v1 --model Qwen/Qwen3-Omni-30B-A3B-Instruct --split canary
set -euo pipefail

PRESET="${1:-cloud}"
shift || true

SPLIT="canary"
ENDPOINT=""
MODEL=""
CLI="${AGENT_LISTENING_CLI:-agent-listening}"
JOBS="4"
RUN_TAG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --split) SPLIT="$2"; shift 2 ;;
    --endpoint) ENDPOINT="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --cli) CLI="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --run) RUN_TAG="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

SAFE_MODEL="${MODEL//\//_}"
RUN_NAME="${RUN_TAG:-${SPLIT}-${PRESET}${SAFE_MODEL:+-$SAFE_MODEL}}"

EXTRA=()
[[ -n "$ENDPOINT" ]] && EXTRA+=(--endpoint "$ENDPOINT")
[[ -n "$MODEL" ]] && EXTRA+=(--model "$MODEL")

echo "==> Doctor check (preset=$PRESET endpoint=${ENDPOINT:-none})"
"$CLI" doctor --preset "$PRESET" ${ENDPOINT:+--endpoint "$ENDPOINT"}

echo "==> Running cached eval (split=$SPLIT run=$RUN_NAME jobs=$JOBS)"
uv run eval/run.py --split "$SPLIT" --run "$RUN_NAME" --cli "$CLI" \
  --preset "$PRESET" "${EXTRA[@]}" --cache --jobs "$JOBS"

echo "==> Pareto summary"
uv run eval/pareto.py --split "$SPLIT" --runs "${RUN_NAME}=${RUN_NAME}"
