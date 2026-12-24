#!/usr/bin/env bash
# One-shot GPU setup script for Vast.ai / RunPod (Ubuntu + CUDA + RTX 3090/4090 24GB)
# Installs ComfyUI, VideoHelperSuite (MP4 export), and downloads LTX-Video & Wan FP8 weights.
set -euo pipefail

COMFY_DIR="${COMFY_DIR:-/workspace/ComfyUI}"
WORKER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "==> Installing Python worker dependencies"
pip install -q -r "${WORKER_DIR}/requirements.txt" huggingface_hub

if [ ! -d "${COMFY_DIR}" ]; then
  echo "==> Cloning ComfyUI into ${COMFY_DIR}"
  git clone https://github.com/comfyanonymous/ComfyUI.git "${COMFY_DIR}"
  pip install -q -r "${COMFY_DIR}/requirements.txt"
fi

VHS_DIR="${COMFY_DIR}/custom_nodes/ComfyUI-VideoHelperSuite"
if [ ! -d "${VHS_DIR}" ]; then
  echo "==> Installing ComfyUI-VideoHelperSuite (MP4 output node)"
  git clone https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git "${VHS_DIR}"
  pip install -q -r "${VHS_DIR}/requirements.txt"
fi

echo "==> Ensuring model directories exist"
mkdir -p \
  "${COMFY_DIR}/models/checkpoints" \
  "${COMFY_DIR}/models/diffusion_models" \
  "${COMFY_DIR}/models/text_encoders" \
  "${COMFY_DIR}/models/vae" \
  "${COMFY_DIR}/models/clip_vision"

download_if_missing() {
  local repo="$1"
  local filename="$2"
  local dest_dir="$3"
  local target="${dest_dir}/$(basename "${filename}")"
  if [ -f "${target}" ]; then
    echo "    [skip] ${target} already exists"
  else
    echo "    [download] ${repo}/${filename} -> ${dest_dir}"
    huggingface-cli download "${repo}" "${filename}" --local-dir "${dest_dir}" --local-dir-use-symlinks False
    if [ "$(dirname "${filename}")" != "." ] && [ -f "${dest_dir}/${filename}" ]; then
      mv "${dest_dir}/${filename}" "${target}"
    fi
  fi
}

echo "==> Downloading LTX-Video distilled checkpoint + T5 text encoder (~10-15s/video on 4090)"
download_if_missing "Lightricks/LTX-Video" "ltx-video-2b-v0.9.5.safetensors" "${COMFY_DIR}/models/checkpoints"
download_if_missing "Comfy-Org/LTX-Video_ComfyUI_repackaged" "split_files/text_encoders/t5xxl_fp8_e4m3fn_scaled.safetensors" "${COMFY_DIR}/models/text_encoders"

echo "==> Downloading Wan FP8 480p models + UMT5 text encoder + VAE"
download_if_missing "Comfy-Org/Wan_2.1_ComfyUI_repackaged" "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" "${COMFY_DIR}/models/text_encoders"
download_if_missing "Comfy-Org/Wan_2.1_ComfyUI_repackaged" "split_files/vae/wan_2.1_vae.safetensors" "${COMFY_DIR}/models/vae"
download_if_missing "Comfy-Org/Wan_2.1_ComfyUI_repackaged" "split_files/clip_vision/clip_vision_h.safetensors" "${COMFY_DIR}/models/clip_vision"
download_if_missing "Comfy-Org/Wan_2.1_ComfyUI_repackaged" "split_files/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors" "${COMFY_DIR}/models/diffusion_models"
download_if_missing "Comfy-Org/Wan_2.1_ComfyUI_repackaged" "split_files/diffusion_models/wan2.1_i2v_480p_14B_fp8_e4m3fn.safetensors" "${COMFY_DIR}/models/diffusion_models"

echo ""
echo "==> Setup complete!"
echo "1) Start ComfyUI in background:"
echo "   nohup python ${COMFY_DIR}/main.py --listen 127.0.0.1 --port 8188 > /workspace/comfyui.log 2>&1 &"
echo "2) Start your Kinetix worker:"
echo "   export BACKEND_URL='https://ai-video-generator-backend-production-6f826b9c.up.railway.app'"
echo "   export WORKER_SECRET='YOUR_RAILWAY_WORKER_SECRET'"
echo "   export WORKER_ID='vast-4090-1'"
echo "   python ${WORKER_DIR}/worker.py"
