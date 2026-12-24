# Self-Hosted GPU Worker (Wan + LTX via ComfyUI)

Turn any rented **Vast.ai** or **RunPod** GPU (RTX 3090 / RTX 4090, 24 GB VRAM) into a video rendering worker connected to your Railway backend.

## Recommended GPU Choice (Best Price/Speed for Free + Ads)
* **Budget starter:** `RTX 3090` (24 GB VRAM) on Vast.ai — **~\$0.15–\$0.22/hr**
* **Best throughput:** `RTX 4090` (24 GB VRAM) on Vast.ai or RunPod — **~\$0.28–\$0.38/hr** (renders fast 480p LTX/Wan clips in ~15–35s)
* **Disk space:** Select at least **60–80 GB** disk so ComfyUI + LTX + Wan FP8 weights fit comfortably.
* **Template:** Any **PyTorch / CUDA (Ubuntu)** or **ComfyUI** template.

## 10-Minute Setup on Vast.ai / RunPod

1. **SSH into your GPU instance** (or open the web terminal).
2. **Copy/clone your `worker/` folder** onto the GPU machine (e.g., `/workspace/worker`).
3. **Run the one-shot setup script** (installs ComfyUI, VideoHelperSuite MP4 node, and downloads LTX + Wan FP8 models):
   ```bash
   cd /workspace/worker
   chmod +x setup_gpu.sh
   ./setup_gpu.sh
   ```
4. **Start ComfyUI in the background:**
   ```bash
   nohup python /workspace/ComfyUI/main.py --listen 127.0.0.1 --port 8188 > /workspace/comfyui.log 2>&1 &
   ```
5. **Start the Kinetix worker** (it waits automatically until ComfyUI is ready, then polls Railway):
   ```bash
   export BACKEND_URL="https://ai-video-generator-backend-production-6f826b9c.up.railway.app"
   export WORKER_SECRET='YOUR_RAILWAY_WORKER_SECRET'
   export WORKER_ID="vast-4090-1"
   python worker.py
   ```
6. Open https://ai-video-generator-frontend-production.up.railway.app/ and generate a real video!

> **Tip:** To upgrade to newer Wan 2.2 / LTX-2.5 weights later, just download the new `.safetensors` into `/workspace/ComfyUI/models/...` and update the filename in `worker/workflows/*.json`—no backend or frontend changes required.
