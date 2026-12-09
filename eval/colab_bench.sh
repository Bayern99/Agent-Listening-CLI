#!/usr/bin/env bash
# Ephemeral Google Colab CUDA benchmark runner for Agent Listening.
# Uses `google-colab-cli` (L4 24GB / A100 / G4 96GB) + SSH local port forwarding
# (`colab ssh --proxy-mode --force`) to expose a private vLLM / SGLang OpenAI-compatible
# multimodal endpoint on 127.0.0.1, runs the cached canary/pilot/holdout benchmark
# (both `local` $0 and `hybrid` verifier-guided cascade), and optionally tears down
# the VM (`--stop`).
#
# Usage:
#   ./eval/colab_bench.sh <target> [--gpu L4|A100|G4] [--session NAME] [--split canary|pilot|holdout] [--stop]
#
# Targets:
#   qwen3-omni-gguf  Qwen/Qwen3-Omni-30B-A3B-Instruct Q4_K_M (llama-server CUDA 13 on L4 24GB — #1 open hybrid)
#   gemma4-12b-qat   google/gemma-4-12B-it-qat-w4a16-ct (vLLM W4A16 on L4 24GB)
#   gemma4-12b       google/gemma-4-12B-it (vLLM BF16 on A100/G4)
#   qwen25-omni      Qwen/Qwen2.5-Omni-7B (vLLM FP8 on L4 24GB)
#   qwen3-omni       Qwen/Qwen3-Omni-30B-A3B-Instruct (vLLM BF16 on G4 96GB / A100 80GB)
#   music-flamingo   nvidia/music-flamingo-hf (vLLM AudioFlamingo3 on L4/A100; note 1-audio cap)
#   moss-music       OpenMOSS-Team/MOSS-Music-8B-Instruct (OpenMOSS SGLang moss-audio on L4/A100)
set -euo pipefail

TARGET="${1:-}"
if [[ -z "$TARGET" ]]; then
  echo "Usage: $0 <qwen3-omni-gguf|gemma4-12b-qat|gemma4-12b|qwen25-omni|qwen3-omni|music-flamingo|moss-music> [--gpu L4] [--session NAME] [--split canary] [--stop]" >&2
  exit 2
fi
shift

GPU="L4"
SESSION="al-bench"
SPLIT="canary"
STOP_AFTER="0"
LOCAL_PORT="18008"
REMOTE_PORT="8008"
CLI="${AGENT_LISTENING_CLI:-$HOME/.cache/agent-listening-eval/wheel-venv-210/bin/agent-listening}"
COLAB_BIN="$(command -v colab || echo "$HOME/.local/bin/colab")"
SSH_KEY="${HOME}/.ssh/id_ed25519"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --split) SPLIT="$2"; shift 2 ;;
    --port) LOCAL_PORT="$2"; shift 2 ;;
    --cli) CLI="$2"; shift 2 ;;
    --stop) STOP_AFTER="1"; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

export AGENT_LISTENING_EVAL_KEY_FILE="${AGENT_LISTENING_EVAL_KEY_FILE:-$HOME/.cache/agent-listening-eval/.gemini-api-key}"
export COLAB_CLI_REQUEST_TIMEOUT="${COLAB_CLI_REQUEST_TIMEOUT:-180}"

RUNTIME="vllm"
case "$TARGET" in
  qwen3-omni-gguf)
    RUNTIME="llama-cuda"
    MODEL_ID="Qwen/Qwen3-Omni-30B-A3B-Instruct"
    SERVE_ARGS='["/content/llama-bin-cu13/llama-b13098/llama-server", "-m", "/content/models/qwen3-omni-30b-q4km.gguf", "--mmproj", "/content/models/mmproj-Q8_0.gguf", "--alias", "Qwen/Qwen3-Omni-30B-A3B-Instruct", "--host", "127.0.0.1", "--port", "'"$REMOTE_PORT"'", "-ngl", "99", "--n-cpu-moe", "6", "-c", "16384", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1"]'
    ;;
  gemma4-12b-qat)
    MODEL_ID="google/gemma-4-12B-it-qat-w4a16-ct"
    SERVE_ARGS='["/content/vllm-venv/bin/vllm", "serve", "google/gemma-4-12B-it-qat-w4a16-ct", "--host", "127.0.0.1", "--port", "'"$REMOTE_PORT"'", "--dtype", "bfloat16", "--max-model-len", "12288", "--gpu-memory-utilization", "0.90", "--limit-mm-per-prompt", "{\"image\": 1, \"audio\": 6}"]'
    ;;
  gemma4-12b)
    MODEL_ID="google/gemma-4-12B-it"
    SERVE_ARGS='["/content/vllm-venv/bin/vllm", "serve", "google/gemma-4-12B-it", "--host", "127.0.0.1", "--port", "'"$REMOTE_PORT"'", "--dtype", "bfloat16", "--max-model-len", "16384", "--gpu-memory-utilization", "0.90", "--limit-mm-per-prompt", "{\"image\": 1, \"audio\": 6}"]'
    ;;
  qwen25-omni)
    MODEL_ID="Qwen/Qwen2.5-Omni-7B"
    SERVE_ARGS='["/content/vllm-venv/bin/vllm", "serve", "Qwen/Qwen2.5-Omni-7B", "--host", "127.0.0.1", "--port", "'"$REMOTE_PORT"'", "--quantization", "fp8", "--dtype", "bfloat16", "--max-model-len", "12288", "--gpu-memory-utilization", "0.90", "--limit-mm-per-prompt", "{\"image\": 1, \"video\": 1, \"audio\": 6}"]'
    ;;
  qwen3-omni)
    MODEL_ID="Qwen/Qwen3-Omni-30B-A3B-Instruct"
    SERVE_ARGS='["/content/vllm-venv/bin/vllm", "serve", "Qwen/Qwen3-Omni-30B-A3B-Instruct", "--host", "127.0.0.1", "--port", "'"$REMOTE_PORT"'", "--dtype", "bfloat16", "--max-model-len", "16384", "--gpu-memory-utilization", "0.90", "--limit-mm-per-prompt", "{\"image\": 1, \"video\": 1, \"audio\": 6}", "--trust-remote-code"]'
    ;;
  music-flamingo)
    MODEL_ID="nvidia/music-flamingo-hf"
    SERVE_ARGS='["/content/vllm-venv/bin/vllm", "serve", "nvidia/music-flamingo-hf", "--host", "127.0.0.1", "--port", "'"$REMOTE_PORT"'", "--dtype", "bfloat16", "--max-model-len", "8192", "--gpu-memory-utilization", "0.90", "--limit-mm-per-prompt", "{\"audio\": 5}", "--trust-remote-code"]'
    ;;
  moss-music)
    RUNTIME="sglang"
    MODEL_ID="OpenMOSS-Team/MOSS-Music-8B-Instruct"
    SERVE_ARGS='["/content/sglang-venv/bin/sglang", "serve", "--model-path", "OpenMOSS-Team/MOSS-Music-8B-Instruct", "--host", "127.0.0.1", "--port", "'"$REMOTE_PORT"'", "--trust-remote-code", "--attention-backend", "triton", "--disable-cuda-graph", "--mem-fraction-static", "0.88", "--context-length", "12288"]'
    ;;
  *)
    echo "Unknown target: $TARGET" >&2
    exit 2
    ;;
esac

echo "==> 1. Ensuring Colab GPU session '$SESSION' (--gpu $GPU)"
if ! "$COLAB_BIN" status -s "$SESSION" >/dev/null 2>&1; then
  "$COLAB_BIN" new -s "$SESSION" --gpu "$GPU"
fi
"$COLAB_BIN" status -s "$SESSION"

echo "==> 2. Installing serving runtime ($RUNTIME) and launching $MODEL_ID on remote 127.0.0.1:$REMOTE_PORT"
"$COLAB_BIN" ssh --force -s "$SESSION" -i "$SSH_KEY.pub" -- "bash -s" <<REMOTE
set -eo pipefail
pkill -f "[v]llm serve" || true
pkill -f "[s]glang" || true
sleep 3
nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv,noheader
command -v uv >/dev/null || pip install -q uv
if [[ "$RUNTIME" == "llama-cuda" ]]; then
  mkdir -p /content/llama-bin-cu13 /content/models
  if [[ ! -f /content/llama-bin-cu13/llama13.tar.gz ]]; then
    curl -fsSL -o /content/llama-bin-cu13/llama13.tar.gz "https://github.com/ggml-org/llama.cpp/releases/download/b13098/llama-b13098-bin-ubuntu-cuda-13.5-x64.tar.gz"
    tar -xzf /content/llama-bin-cu13/llama13.tar.gz -C /content/llama-bin-cu13
  fi
  [[ -f /content/models/mmproj-Q8_0.gguf ]] || curl -fsSL -o /content/models/mmproj-Q8_0.gguf "https://huggingface.co/ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF/resolve/main/mmproj-Qwen3-Omni-30B-A3B-Instruct-Q8_0.gguf" &
  P1=\$!
  [[ -f /content/models/qwen3-omni-30b-q4km.gguf ]] || curl -fsSL -o /content/models/qwen3-omni-30b-q4km.gguf "https://huggingface.co/ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF/resolve/main/Qwen3-Omni-30B-A3B-Instruct-Q4_K_M.gguf" &
  P2=\$!
  wait "\$P1" "\$P2"
  export LD_LIBRARY_PATH="/content/llama-bin-cu13/llama-b13098:/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-}"
  PY_BIN=python3
elif [[ "$RUNTIME" == "vllm" ]]; then
  if [[ ! -d /content/vllm-venv ]]; then
    uv venv /content/vllm-venv --python 3.12
    uv pip install --python /content/vllm-venv/bin/python "vllm[audio]" soundfile librosa av >/tmp/al-install.log 2>&1
  fi
  PY_BIN=/content/vllm-venv/bin/python
else
  if [[ ! -d /content/moss-sglang ]]; then
    git clone --depth 1 -b moss-audio https://github.com/OpenMOSS/sglang.git /content/moss-sglang
  fi
  if [[ ! -d /content/sglang-venv ]]; then
    uv venv /content/sglang-venv --python 3.12
    uv pip install --python /content/sglang-venv/bin/python -e "/content/moss-sglang/python[all]" soundfile librosa av ninja nvidia-cudnn-cu12==9.16.0.29 >/tmp/al-install.log 2>&1
  fi
  PY_BIN=/content/sglang-venv/bin/python
fi
"\$PY_BIN" - <<'PY'
import json, subprocess
cmd = json.loads('''$SERVE_ARGS''')
log = open("/tmp/al-serve.log", "wb")
p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
print("STARTED_PID:", p.pid)
PY
REMOTE

echo "==> 3. Opening encrypted SSH local port forward 127.0.0.1:$LOCAL_PORT -> remote 127.0.0.1:$REMOTE_PORT"
ssh -N -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" \
  -i "$SSH_KEY" \
  -o "ProxyCommand=${COLAB_BIN} ssh --proxy-mode --force -s ${SESSION} -i ${SSH_KEY}.pub" \
  -o StrictHostKeyChecking=no \
  -o UserKnownHostsFile=/dev/null \
  -o ServerAliveInterval=30 \
  root@colab-runtime >/tmp/al-tunnel.log 2>&1 &
TUNNEL_PID=$!

cleanup() {
  kill "$TUNNEL_PID" 2>/dev/null || true
  wait "$TUNNEL_PID" 2>/dev/null || true
  if [[ "$STOP_AFTER" == "1" ]]; then
    echo "==> Stopping Colab session '$SESSION'"
    "$COLAB_BIN" stop -s "$SESSION" || true
    "$COLAB_BIN" usage || true
  fi
}
trap cleanup EXIT

echo "==> 4. Waiting for OpenAI-compatible /v1/models readiness (may take 2-6 min on first weight download)"
READY=0
for i in $(seq 1 90); do
  if curl -fsS --max-time 3 "http://127.0.0.1:${LOCAL_PORT}/v1/models" >/dev/null 2>&1; then
    READY=1
    echo "   ready after ${i}x5s"
    break
  fi
  if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
    echo "ERROR: SSH tunnel exited early:" >&2
    cat /tmp/al-tunnel.log >&2
    exit 1
  fi
  sleep 5
done
if [[ "$READY" != "1" ]]; then
  echo "ERROR: Remote server did not become ready. Check /tmp/al-serve.log on '$SESSION'." >&2
  exit 1
fi

ENDPOINT="http://127.0.0.1:${LOCAL_PORT}/v1"
"$CLI" doctor --preset local --endpoint "$ENDPOINT"

echo "==> 5. Running cached ${SPLIT} benchmark: local (\$0 cloud) & hybrid (cascade)"
RUN_LOCAL="${SPLIT}-local-colab-${TARGET}"
RUN_HYBRID="${SPLIT}-hybrid-colab-${TARGET}"
uv run eval/run.py --split "$SPLIT" --run "$RUN_LOCAL" --cli "$CLI" \
  --preset local --endpoint "$ENDPOINT" --model "$MODEL_ID" --cache --jobs 2
uv run eval/run.py --split "$SPLIT" --run "$RUN_HYBRID" --cli "$CLI" \
  --preset hybrid --endpoint "$ENDPOINT" --model "$MODEL_ID" --cache --jobs 2

echo "==> 6. Updated Pareto comparison"
uv run eval/pareto.py --split "$SPLIT" --runs \
  cloud="${SPLIT}-cloud-p1" \
  hybrid-cloud="${SPLIT}-hybrid-cloud" \
  "local-${TARGET}=${RUN_LOCAL}" \
  "hybrid-${TARGET}=${RUN_HYBRID}"
