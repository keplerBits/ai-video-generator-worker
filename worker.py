"""
Self-hosted GPU Worker for AI Video Generator (Wan 2.2 / LTX-2 via ComfyUI).

Polls the Spring Boot backend on Railway for PENDING jobs, renders them locally
using ComfyUI's REST API (or a built-in --mock mode for local testing), uploads
the resulting MP4 directly to Railway Bucket via presigned PUT URL, and reports
completion or failure back to the backend.
"""

import argparse
import json
import logging
import os
import pathlib
import random
import time
import urllib.parse
from typing import Any, Optional

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("video-worker")

SAMPLE_VIDEO_URLS = [
    "https://interactive-examples.mdn.mozilla.net/media/cc0-videos/flower.mp4",
    "https://www.w3schools.com/html/mov_bbb.mp4",
]

ASPECT_DIMENSIONS = {
    "16:9": (832, 480),
    "9:16": (480, 832),
    "1:1": (512, 512),
}


class VideoWorker:
    def __init__(
        self,
        backend_url: str,
        worker_secret: str,
        worker_id: str,
        comfyui_url: str,
        workflows_dir: pathlib.Path,
        poll_interval: float,
        mock_mode: bool,
    ) -> None:
        self.backend_url = backend_url.rstrip("/")
        self.worker_secret = worker_secret
        self.worker_id = worker_id
        self.comfyui_url = comfyui_url.rstrip("/")
        self.workflows_dir = workflows_dir
        self.poll_interval = poll_interval
        self.mock_mode = mock_mode
        self.session = requests.Session()
        self.session.headers.update({"X-Worker-Secret": worker_secret})

    def run_forever(self) -> None:
        log.info(
            "Worker '%s' started (backend=%s, comfyui=%s, mock=%s)",
            self.worker_id,
            self.backend_url,
            self.comfyui_url,
            self.mock_mode,
        )
        if not self.mock_mode:
            self.wait_for_comfyui_ready()
        while True:
            try:
                job = self.claim_next_job()
                if not job:
                    time.sleep(self.poll_interval)
                    continue
                self.process_job(job)
            except KeyboardInterrupt:
                log.info("Shutting down worker...")
                break
            except Exception as exc:
                log.exception("Unexpected worker loop error: %s", exc)
                time.sleep(self.poll_interval)

    def wait_for_comfyui_ready(self) -> None:
        log.info("Waiting for ComfyUI at %s ...", self.comfyui_url)
        while True:
            try:
                resp = requests.get(f"{self.comfyui_url}/system_stats", timeout=5)
                if resp.status_code == 200:
                    log.info("ComfyUI is ready!")
                    return
            except Exception:
                pass
            time.sleep(3)

    def claim_next_job(self) -> Optional[dict[str, Any]]:
        resp = self.session.post(
            f"{self.backend_url}/internal/worker/claim",
            json={"workerId": self.worker_id},
            timeout=15,
        )
        if resp.status_code == 204:
            return None
        resp.raise_for_status()
        return resp.json()

    def process_job(self, job: dict[str, Any]) -> None:
        job_id = job["jobId"]
        model_id = job["modelId"]
        log.info("Claimed job=%s model=%s mode=%s", job_id, model_id, job["mode"])
        try:
            mp4_bytes = (
                self.render_mock(job) if self.mock_mode else self.render_with_comfyui(job)
            )
            self.upload_mp4(job["outputVideoUploadUrl"], mp4_bytes)
            self.mark_complete(job_id, job["outputVideoKey"])
            log.info("Completed job=%s (%d bytes uploaded)", job_id, len(mp4_bytes))
        except Exception as exc:
            log.exception("Job=%s failed: %s", job_id, exc)
            self.mark_failed(job_id, str(exc)[:500])

    def render_mock(self, job: dict[str, Any]) -> bytes:
        time.sleep(2)
        headers = {"User-Agent": "Mozilla/5.0"}
        last_err: Optional[Exception] = None
        for url in SAMPLE_VIDEO_URLS:
            try:
                resp = requests.get(url, headers=headers, timeout=60)
                resp.raise_for_status()
                return resp.content
            except Exception as exc:
                last_err = exc
                log.warning("Sample video URL %s failed: %s", url, exc)
        raise RuntimeError(f"All mock sample video URLs failed: {last_err}")

    def render_with_comfyui(self, job: dict[str, Any]) -> bytes:
        workflow_path = self.workflows_dir / f"{job['modelId']}.json"
        if not workflow_path.exists():
            raise FileNotFoundError(
                f"Missing ComfyUI API workflow JSON at {workflow_path}. "
                "Export your Wan/LTX workflow using ComfyUI 'Save (API Format)'."
            )

        workflow = json.loads(workflow_path.read_text(encoding="utf-8"))
        width, height = ASPECT_DIMENSIONS.get(job.get("aspectRatioValue", "16:9"), (832, 480))
        uploaded_image_name = None

        if job["mode"] == "IMAGE_TO_VIDEO" and job.get("inputImageDownloadUrl"):
            uploaded_image_name = self.upload_input_image_to_comfyui(
                job["jobId"], job["inputImageDownloadUrl"]
            )

        duration_sec = int(job.get("durationSec", 5))
        frames_16fps = duration_sec * 16 + 1
        frames_24fps = duration_sec * 24 + 1
        seed = random.randint(1, 2**31 - 1)

        workflow = self.inject_placeholders(
            workflow,
            {
                "{{PROMPT}}": job["prompt"],
                "{{NEGATIVE_PROMPT}}": job.get("negativePrompt") or "blurry, low quality, distorted, watermark",
                "{{WIDTH}}": width,
                "{{HEIGHT}}": height,
                "{{DURATION_SEC}}": duration_sec,
                "{{FRAMES_16FPS}}": frames_16fps,
                "{{FRAMES_24FPS}}": frames_24fps,
                "{{SEED}}": seed,
                "{{INPUT_IMAGE}}": uploaded_image_name or "",
            },
        )

        queue_resp = requests.post(
            f"{self.comfyui_url}/prompt",
            json={"prompt": workflow},
            timeout=30,
        )
        queue_resp.raise_for_status()
        prompt_id = queue_resp.json()["prompt_id"]
        log.info("Queued ComfyUI prompt_id=%s for job=%s", prompt_id, job["jobId"])

        output_file = self.wait_for_comfyui_video(prompt_id)
        params = urllib.parse.urlencode(
            {
                "filename": output_file["filename"],
                "subfolder": output_file.get("subfolder", ""),
                "type": output_file.get("type", "output"),
            }
        )
        video_resp = requests.get(f"{self.comfyui_url}/view?{params}", timeout=120)
        video_resp.raise_for_status()
        return video_resp.content

    def upload_input_image_to_comfyui(self, job_id: str, image_url: str) -> str:
        img_resp = requests.get(image_url, timeout=60)
        img_resp.raise_for_status()
        filename = f"{job_id}.png"
        upload_resp = requests.post(
            f"{self.comfyui_url}/upload/image",
            files={"image": (filename, img_resp.content, "image/png")},
            timeout=60,
        )
        upload_resp.raise_for_status()
        return upload_resp.json()["name"]

    def wait_for_comfyui_video(self, prompt_id: str, timeout_sec: int = 600) -> dict[str, Any]:
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            hist_resp = requests.get(f"{self.comfyui_url}/history/{prompt_id}", timeout=15)
            hist_resp.raise_for_status()
            data = hist_resp.json()
            if prompt_id in data:
                outputs = data[prompt_id].get("outputs", {})
                for node_out in outputs.values():
                    for key in ("gifs", "videos"):
                        items = node_out.get(key)
                        if items:
                            return items[0]
                raise RuntimeError("ComfyUI finished but produced no video output node")
            time.sleep(2)
        raise TimeoutError(f"ComfyUI timed out after {timeout_sec}s for prompt_id={prompt_id}")

    @staticmethod
    def inject_placeholders(obj: Any, replacements: dict[str, Any]) -> Any:
        if isinstance(obj, dict):
            return {k: VideoWorker.inject_placeholders(v, replacements) for k, v in obj.items()}
        if isinstance(obj, list):
            return [VideoWorker.inject_placeholders(v, replacements) for v in obj]
        if isinstance(obj, str) and obj in replacements:
            return replacements[obj]
        return obj

    @staticmethod
    def upload_mp4(upload_url: str, mp4_bytes: bytes) -> None:
        resp = requests.put(
            upload_url,
            data=mp4_bytes,
            headers={"Content-Type": "video/mp4"},
            timeout=120,
        )
        resp.raise_for_status()

    def mark_complete(self, job_id: str, output_video_key: str) -> None:
        resp = self.session.post(
            f"{self.backend_url}/internal/worker/jobs/{job_id}/complete",
            json={"outputVideoKey": output_video_key},
            timeout=15,
        )
        resp.raise_for_status()

    def mark_failed(self, job_id: str, error_message: str) -> None:
        resp = self.session.post(
            f"{self.backend_url}/internal/worker/jobs/{job_id}/fail",
            json={"errorMessage": error_message},
            timeout=15,
        )
        resp.raise_for_status()


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-hosted ComfyUI Video Worker")
    parser.add_argument("--backend-url", default=os.getenv("BACKEND_URL", "http://localhost:8080"))
    parser.add_argument(
        "--worker-secret", default=os.getenv("WORKER_SECRET", "local-dev-worker-secret")
    )
    parser.add_argument("--worker-id", default=os.getenv("WORKER_ID", "gpu-worker-1"))
    parser.add_argument("--comfyui-url", default=os.getenv("COMFYUI_URL", "http://127.0.0.1:8188"))
    parser.add_argument("--workflows-dir", default=os.getenv("WORKFLOWS_DIR", "./workflows"))
    parser.add_argument("--poll-interval", type=float, default=2.0)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Skip ComfyUI and upload a sample MP4 to test the full Railway queue end-to-end",
    )
    args = parser.parse_args()

    worker = VideoWorker(
        backend_url=args.backend_url,
        worker_secret=args.worker_secret,
        worker_id=args.worker_id,
        comfyui_url=args.comfyui_url,
        workflows_dir=pathlib.Path(args.workflows_dir),
        poll_interval=args.poll_interval,
        mock_mode=args.mock,
    )
    worker.run_forever()


if __name__ == "__main__":
    main()
