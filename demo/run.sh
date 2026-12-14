#!/usr/bin/env bash
# Stage the patched base model (if needed) and launch the MISA Gradio demo locally.
#
# Examples:
#   bash run.sh --checkpoint ../checkpoints/finetune.pth
#   MISA_CHECKPOINT_REPO=kyoyachuan/MISA_CATI bash run.sh --preload

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_DIR="${MISA_BASE_MODEL_DIR:-$SCRIPT_DIR/base_model}"
CHECKPOINT="${MISA_CHECKPOINT_PATH:-}"
PORT="${GRADIO_SERVER_PORT:-7860}"
HOST="${GRADIO_SERVER_NAME:-127.0.0.1}"
PRELOAD="${MISA_PRELOAD:-0}"
SHARE="${GRADIO_SHARE:-0}"
SKIP_PREPARE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --checkpoint)
      CHECKPOINT="$2"
      shift 2
      ;;
    --model-path)
      MODEL_DIR="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    --host)
      HOST="$2"
      shift 2
      ;;
    --preload)
      PRELOAD=1
      shift
      ;;
    --share)
      SHARE=1
      shift
      ;;
    --skip-prepare)
      SKIP_PREPARE=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: bash run.sh [options]

Options:
  --checkpoint PATH   Path to MISA finetune.pth (or set MISA_CHECKPOINT_REPO)
  --model-path DIR    Directory to stage ByteDance/Sa2VA-1B + MISA overlay (default: ./base_model)
  --host HOST         Bind address (default: 127.0.0.1)
  --port PORT         Port to serve Gradio on (default: 7860)
  --preload           Eagerly load MISA weights onto GPU at startup
  --share             Create a temporary public gradio.live link
  --skip-prepare      Skip running prepare_base_model.py before launch
EOF
      exit 0
      ;;
    *)
      echo "[error] Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

export MISA_BASE_MODEL_DIR="$MODEL_DIR"
export GRADIO_SERVER_NAME="$HOST"
export GRADIO_SERVER_PORT="$PORT"
export MISA_PRELOAD="$PRELOAD"
export GRADIO_SHARE="$SHARE"

if [[ -n "$CHECKPOINT" ]]; then
  export MISA_CHECKPOINT_PATH="$CHECKPOINT"
fi

if [[ "$SKIP_PREPARE" -eq 0 ]]; then
  echo "[info] Ensuring patched ByteDance/Sa2VA-1B base model is staged at $MODEL_DIR ..."
  python3 "$SCRIPT_DIR/prepare_base_model.py" --out "$MODEL_DIR"
fi

echo "[info] Launching MISA Gradio demo on http://${HOST}:${PORT} ..."
exec python3 "$SCRIPT_DIR/app.py"
