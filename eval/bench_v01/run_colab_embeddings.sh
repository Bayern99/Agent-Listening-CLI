#!/usr/bin/env bash
# Ephemeral Colab L4 all-layer embedding extraction for MERT-v2-30s & MuQ-large-msd-iter.
# Strictly stops the Colab VM in EXIT trap to keep Compute Unit consumption minimal (< 2 CU).
set -euo pipefail

SESSION="${1:-al-tier05-embed}"
GPU="${2:-L4}"
EVAL_DIR="${AGENT_LISTENING_EVAL_DIR:-$HOME/.cache/agent-listening-eval}"
BENCH_DIR="$EVAL_DIR/bench_v01"
OUT_DIR="$BENCH_DIR/embeddings"
COLAB_BIN="$(command -v colab || echo "$HOME/.local/bin/colab")"
SSH_KEY="${HOME}/.ssh/id_ed25519"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$OUT_DIR"

echo "==> 1. Packing compressed Benchmark v0.1 audio archive (MLB + MUSE + PitchBench)"
TAR_LOCAL="/tmp/bench_v01_embed_audio.tar.gz"
(
  cd "$BENCH_DIR"
  tar -czf "$TAR_LOCAL" manifest.json musiclistenbench muse pitchbench/a1_single_pitch pitchbench/c1_chord_count pitchbench/c2_dyad_interval pitchbench/c3_chord_quality
)
ls -lh "$TAR_LOCAL"

cleanup() {
  echo "==> Stopping ephemeral Colab session '$SESSION' to protect CU balance"
  "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
  "$COLAB_BIN" usage || true
  rm -f "$TAR_LOCAL"
}
trap cleanup EXIT

echo "==> 2. Starting ephemeral Colab session '$SESSION' (--gpu $GPU)"
"$COLAB_BIN" new -s "$SESSION" --gpu "$GPU"
sleep 3
"$COLAB_BIN" status -s "$SESSION"

SSH_OPTS=(
  -i "$SSH_KEY"
  -o "ProxyCommand=${COLAB_BIN} ssh --proxy-mode -s ${SESSION} -i ${SSH_KEY}.pub"
  -o StrictHostKeyChecking=no
  -o UserKnownHostsFile=/dev/null
  -o ServerAliveInterval=30
)

echo "==> 3. Preparing remote dir & uploading archive + extractor script to Colab"
"$COLAB_BIN" ssh -s "$SESSION" -i "$SSH_KEY.pub" -- "mkdir -p /content/bench_embed/audio /content/bench_embed/out"
scp "${SSH_OPTS[@]}" "$TAR_LOCAL" "$SCRIPT_DIR/colab_extract_embeddings.py" root@colab-runtime:/content/bench_embed/

echo "==> 4. Installing deps and extracting all-layer MERT-v2-30s + MuQ embeddings on GPU"
"$COLAB_BIN" ssh -s "$SESSION" -i "$SSH_KEY.pub" -- "bash -s" <<'REMOTE'
set -eo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd /content/bench_embed
tar -xzf bench_v01_embed_audio.tar.gz -C /content/bench_embed/audio
command -v uv >/dev/null || pip install -q uv
uv venv /content/embed-venv --python 3.12
uv pip install --python /content/embed-venv/bin/python \
  "torch>=2.5" "torchaudio>=2.5" "transformers>=4.53,<5.0" "huggingface-hub" \
  "safetensors" "soundfile" "soxr" "numpy>=1.26,<2.3" "muq" "einops" >/tmp/embed-install.log 2>&1
/content/embed-venv/bin/python /content/bench_embed/colab_extract_embeddings.py \
  --manifest /content/bench_embed/audio/manifest.json \
  --audio-root /content/bench_embed/audio \
  --out-dir /content/bench_embed/out \
  --models mert2 muq
ls -lh /content/bench_embed/out
REMOTE

echo "==> 5. Downloading compressed .npz embedding caches back to $OUT_DIR"
scp "${SSH_OPTS[@]}" \
  root@colab-runtime:/content/bench_embed/out/mert_v2_30s_layers.npz \
  root@colab-runtime:/content/bench_embed/out/muq_large_layers.npz \
  root@colab-runtime:/content/bench_embed/out/extraction_summary.json \
  "$OUT_DIR/"
ls -lh "$OUT_DIR"
echo "==> Done! EXIT trap will now stop Colab session '$SESSION'."
