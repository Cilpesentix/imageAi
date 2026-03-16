import os

# ── Redirect HuggingFace cache BEFORE any HF/diffusers/transformers import ──
# huggingface_hub locks its cache path at module-level the moment it is first
# imported. Setting HF_HOME here (before all other imports) guarantees that
# downloads never land on the C: system drive regardless of how the server is
# invoked. The .env value is a fallback for deployments where the OS env var
# is not set at the system level.
_hf_home = os.environ.get("HF_HOME")
if not _hf_home:
    # Read only the HF_HOME line from .env without importing dotenv yet
    _env_path = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.isfile(_env_path):
        with open(_env_path) as _f:
            for _line in _f:
                _line = _line.strip()
                if _line.startswith("HF_HOME="):
                    _hf_home = _line.split("=", 1)[1].strip()
                    break
if _hf_home:
    os.environ["HF_HOME"] = _hf_home
    os.makedirs(_hf_home, exist_ok=True)

import io
import uuid
import asyncio
import base64
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image

# Compatibility shim: diffusers â‰¤0.33 imports FLAX_WEIGHTS_NAME removed in transformers 5.x
import transformers.utils as _tu
if not hasattr(_tu, "FLAX_WEIGHTS_NAME"):
    _tu.FLAX_WEIGHTS_NAME = "flax_model.msgpack"
# Compatibility shim: basicsr==1.4.2 imports rgb_to_grayscale from
# torchvision.transforms.functional_tensor which was removed in torchvision>=0.17.
# Expose a stub module so basicsr (and gfpgan/realesrgan which depend on it) can import.
import sys as _sys
import types as _types
if "torchvision.transforms.functional_tensor" not in _sys.modules:
    try:
        import torchvision.transforms.functional_tensor  # noqa: F401 (exists on old versions)
    except ModuleNotFoundError:
        import torchvision.transforms.functional as _tvf_new
        _ft_stub = _types.ModuleType("torchvision.transforms.functional_tensor")
        _ft_stub.rgb_to_grayscale = _tvf_new.rgb_to_grayscale
        _sys.modules["torchvision.transforms.functional_tensor"] = _ft_stub
        del _tvf_new, _ft_stub
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from diffusers import DPMSolverMultistepScheduler
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# â”€â”€ Config â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
BASE_MODEL_ID       = os.getenv("MODEL_ID",         "runwayml/stable-diffusion-v1-5")
REFINER_MODEL_ID    = os.getenv("REFINER_MODEL_ID", "")  # e.g. stabilityai/stable-diffusion-xl-refiner-1.0
HF_TOKEN            = os.getenv("HF_TOKEN")
DEVICE              = "cuda" if torch.cuda.is_available() else "cpu"
TORCH_DTYPE         = torch.float16 if DEVICE == "cuda" else torch.float32
HIGH_NOISE_FRAC     = float(os.getenv("HIGH_NOISE_FRAC",     "0.8"))
ENABLE_REFINER      = os.getenv("ENABLE_REFINER",      "true").lower() == "true"
ENABLE_UPSCALER     = os.getenv("ENABLE_UPSCALER",     "true").lower() == "true"
ENABLE_FACE_RESTORE = os.getenv("ENABLE_FACE_RESTORE", "true").lower() == "true"

# Nudity filter — set NUDITY_THRESHOLD=0.0 to disable, 0.0–1.0 (default 0.5)
# Any detected nude class whose confidence exceeds the threshold blocks the image.
ENABLE_NUDITY_FILTER  = os.getenv("ENABLE_NUDITY_FILTER", "true").lower() == "true"
NUDITY_THRESHOLD      = float(os.getenv("NUDITY_THRESHOLD", "0.5"))  # 0–1

# Watermark ───────────────────────────────────────────────────────────────────
# Place your logo at assets/logo.png (PNG with transparency recommended).
# The watermark is stamped onto every generated image in the bottom-right corner.
ENABLE_WATERMARK      = os.getenv("ENABLE_WATERMARK",   "true").lower() == "true"
WATERMARK_LOGO_PATH   = os.getenv("WATERMARK_LOGO",     "assets/logo.png")
WATERMARK_APP_NAME    = os.getenv("WATERMARK_APP_NAME", "Snivogram")
# Logo height as a fraction of the generated image height (0.0–1.0)
WATERMARK_SCALE       = float(os.getenv("WATERMARK_SCALE",   "0.06"))
# Overall opacity of the entire watermark stamp (0=invisible, 255=opaque)
WATERMARK_OPACITY     = int(os.getenv("WATERMARK_OPACITY",   "200"))
# Padding from the edges in pixels
WATERMARK_PADDING     = int(os.getenv("WATERMARK_PADDING",   "16"))

_watermark_stamp: Optional[Image.Image] = None  # pre-built, cached at startup

# NudeNet labels considered explicit (https://github.com/notAI-tech/NudeNet#classes)
_EXPLICIT_LABELS = {
    "EXPOSED_ANUS",
    "EXPOSED_BREAST_F",
    "EXPOSED_BUTTOCKS",
    "EXPOSED_GENITALIA_F",
    "EXPOSED_GENITALIA_M",
}

app = FastAPI(
    title="SD Multi-Stage Image Pipeline",
    description="Prompt â†’ SD Base â†’ Img2Img Refiner â†’ Real-ESRGAN Upscaler â†’ GFPGAN Face Restoration",
    version="2.0.0",
)

# â”€â”€ Global pipeline handles â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
base_pipe:    Optional[Any] = None
refiner_pipe: Optional[Any] = None
upsampler     = None   # RealESRGANer  (set when realesrgan is installed)
face_restorer = None   # GFPGANer      (set when gfpgan is installed)
nude_detector = None   # NudeDetector  (set when nudenet is installed)


class _NudityBlockedError(Exception):
    """Raised when NudeNet flags the image above the configured threshold."""


# ── Job queue & store ─────────────────────────────────────────────────────────
# jobs[job_id]:
#   status:      "queued" | "processing" | "completed" | "failed" | "blocked"
#   stage:       human-readable current stage (e.g. "SD Base generation")
#   queue_pos:   position in queue (0 = currently processing)
#   queued_at, started_at, finished_at: ISO-8601 UTC strings
#   result:      dict with image_base64 + metadata  (completed only)
#   error:       error message string               (failed / blocked only)
jobs: Dict[str, Dict[str, Any]] = {}
_job_queue: asyncio.Queue        # initialised in startup
_executor = ThreadPoolExecutor(max_workers=1)  # single GPU worker


def load_pipelines() -> None:
    global base_pipe, refiner_pipe, upsampler, face_restorer

    # Import specific pipeline classes directly — avoids auto_pipeline.py
    # which unconditionally imports HunyuanDiT -> MT5Tokenizer and crashes
    # when sentencepiece is absent or transformers version does not export it.
    from diffusers import (
        StableDiffusionXLPipeline,
        StableDiffusionXLImg2ImgPipeline,
        StableDiffusionPipeline,
        StableDiffusionImg2ImgPipeline,
    )

    logger.info(f"[1/4] Loading base model '{BASE_MODEL_ID}' on {DEVICE}...")

    # Detect architecture from MODEL_ID and pick the right pipeline class
    model_id_lower = BASE_MODEL_ID.lower()
    is_xl = "xl" in model_id_lower or "sdxl" in model_id_lower
    BasePipelineCls = StableDiffusionXLPipeline if is_xl else StableDiffusionPipeline
    RefinerPipelineCls = StableDiffusionXLImg2ImgPipeline if is_xl else StableDiffusionImg2ImgPipeline

    load_kwargs = dict(
        torch_dtype=TORCH_DTYPE,
        token=HF_TOKEN or None,
    )
    if not is_xl:
        load_kwargs["safety_checker"] = None
        load_kwargs["requires_safety_checker"] = False

    base_pipe = BasePipelineCls.from_pretrained(BASE_MODEL_ID, **load_kwargs)
    base_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        base_pipe.scheduler.config, use_karras_sigmas=True
    )
    base_pipe = base_pipe.to(DEVICE)
    if DEVICE == "cuda":
        base_pipe.enable_attention_slicing()
    logger.info(f"[1/4] Base model ready ({type(base_pipe).__name__}).")

    if ENABLE_REFINER:
        if REFINER_MODEL_ID:
            logger.info(f"[2/4] Loading refiner model '{REFINER_MODEL_ID}' on {DEVICE}...")
            refiner_load_kwargs = dict(torch_dtype=TORCH_DTYPE, token=HF_TOKEN or None)
            if not is_xl:
                refiner_load_kwargs["safety_checker"] = None
                refiner_load_kwargs["requires_safety_checker"] = False
            refiner_pipe = RefinerPipelineCls.from_pretrained(REFINER_MODEL_ID, **refiner_load_kwargs)
            refiner_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                refiner_pipe.scheduler.config, use_karras_sigmas=True
            )
        else:
            logger.info("[2/4] REFINER_MODEL_ID not set — building refiner by sharing base model weights...")
            if is_xl:
                refiner_pipe = RefinerPipelineCls(
                    vae=base_pipe.vae,
                    text_encoder=base_pipe.text_encoder,
                    text_encoder_2=base_pipe.text_encoder_2,
                    tokenizer=base_pipe.tokenizer,
                    tokenizer_2=base_pipe.tokenizer_2,
                    unet=base_pipe.unet,
                    scheduler=base_pipe.scheduler,
                )
            else:
                refiner_pipe = RefinerPipelineCls(
                    vae=base_pipe.vae,
                    text_encoder=base_pipe.text_encoder,
                    tokenizer=base_pipe.tokenizer,
                    unet=base_pipe.unet,
                    scheduler=base_pipe.scheduler,
                    safety_checker=None,
                    feature_extractor=base_pipe.feature_extractor,
                    requires_safety_checker=False,
                )
        refiner_pipe = refiner_pipe.to(DEVICE)
        if DEVICE == "cuda":
            refiner_pipe.enable_attention_slicing()
        logger.info(f"[2/4] Refiner ready ({type(refiner_pipe).__name__}).")
    else:
        logger.info("[2/4] Refiner disabled (ENABLE_REFINER=false).")

    # Stage 3: Real-ESRGAN Upscaler
    if ENABLE_UPSCALER:
        try:
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer
            rrdb = RRDBNet(
                num_in_ch=3, num_out_ch=3,
                num_feat=64, num_block=23, num_grow_ch=32, scale=4,
            )
            upsampler = RealESRGANer(
                scale=4,
                model_path="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
                model=rrdb,
                tile=512,
                tile_pad=10,
                pre_pad=0,
                half=(DEVICE == "cuda"),
            )
            logger.info("[3/4] Real-ESRGAN upscaler ready.")
        except ImportError:
            logger.warning("[3/4] realesrgan not installed - upscaler skipped. Run: pip install realesrgan")
    else:
        logger.info("[3/4] Upscaler disabled (ENABLE_UPSCALER=false).")

    # Stage 4: GFPGAN Face Restorer
    if ENABLE_FACE_RESTORE:
        try:
            from gfpgan import GFPGANer
            face_restorer = GFPGANer(
                model_path="https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
                upscale=1,
                arch="clean",
                channel_multiplier=2,
                bg_upsampler=None,
            )
            logger.info("[4/4] GFPGAN face restorer ready.")
        except ImportError:
            logger.warning("[4/4] gfpgan not installed - face restoration skipped. Run: pip install gfpgan")
    else:
        logger.info("[4/4] Face restorer disabled (ENABLE_FACE_RESTORE=false).")

    # NudeNet nudity detector
    if ENABLE_NUDITY_FILTER:
        try:
            from nudenet import NudeDetector
            nude_detector = NudeDetector()
            logger.info(f"Nudity filter enabled (threshold={NUDITY_THRESHOLD}).")
        except ImportError:
            logger.warning("nudenet not installed - nudity filter disabled. Run: pip install nudenet")
    else:
        logger.info("Nudity filter disabled (ENABLE_NUDITY_FILTER=false).")

    # Watermark stamp
    global _watermark_stamp
    if ENABLE_WATERMARK:
        _watermark_stamp = _build_watermark_stamp(WATERMARK_LOGO_PATH, logo_height_px=48)
        if os.path.isfile(WATERMARK_LOGO_PATH):
            logger.info(f"Watermark ready (logo={WATERMARK_LOGO_PATH}, app='{WATERMARK_APP_NAME}').")
        else:
            logger.warning(
                f"Watermark logo not found at '{WATERMARK_LOGO_PATH}' -"
                " text-only watermark will be used. Place logo.png in assets/."
            )
    else:
        logger.info("Watermark disabled (ENABLE_WATERMARK=false).")

    logger.info("All pipeline stages initialised.")

async def _job_worker() -> None:
    """Background coroutine: processes one job at a time from the queue."""
    global _job_queue
    loop = asyncio.get_event_loop()
    while True:
        job_id, req = await _job_queue.get()
        # Update queue positions for all still-queued jobs
        for jid, jdata in jobs.items():
            if jdata["status"] == "queued" and jid != job_id:
                jdata["queue_pos"] = max(0, jdata["queue_pos"] - 1)
        jobs[job_id]["status"]     = "processing"
        jobs[job_id]["stage"]      = "Starting pipeline"
        jobs[job_id]["queue_pos"]  = 0
        jobs[job_id]["started_at"] = datetime.now(timezone.utc).isoformat()
        try:
            result = await loop.run_in_executor(_executor, _run_pipeline_sync, job_id, req)
            jobs[job_id]["status"]      = "completed"
            jobs[job_id]["stage"]       = "Done"
            jobs[job_id]["result"]      = result
        except _NudityBlockedError as exc:
            jobs[job_id]["status"] = "blocked"
            jobs[job_id]["stage"]  = "Blocked by nudity filter"
            jobs[job_id]["error"]  = str(exc)
        except Exception as exc:
            logger.error(f"Job {job_id} failed: {exc}", exc_info=True)
            jobs[job_id]["status"] = "failed"
            jobs[job_id]["stage"]  = "Failed"
            jobs[job_id]["error"]  = str(exc)
        finally:
            jobs[job_id]["finished_at"] = datetime.now(timezone.utc).isoformat()
            _job_queue.task_done()


@app.on_event("startup")
async def startup_event() -> None:
    global _job_queue
    load_pipelines()
    _job_queue = asyncio.Queue()
    asyncio.create_task(_job_worker())

    refiner_label = (
        REFINER_MODEL_ID if REFINER_MODEL_ID
        else f"(shares weights of {BASE_MODEL_ID})"
    )
    upscaler_label = "RealESRGAN_x4plus" if upsampler is not None else "disabled"
    logger.info("=" * 60)
    logger.info("  Loaded models:")
    logger.info(f"    Base     : {BASE_MODEL_ID}")
    logger.info(f"    Refiner  : {refiner_label  if ENABLE_REFINER  else 'disabled'}")
    logger.info(f"    Upscaler : {upscaler_label}")
    logger.info(f"    Face     : {'GFPGAN' if face_restorer is not None else 'disabled'}")
    logger.info("=" * 60)


# â”€â”€ Schemas â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
class GenerationRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1000, description="Text prompt")
    negative_prompt: Optional[str] = Field(
        "cartoon, anime, illustration, painting, drawing, render, cgi, 3d, "
        "blurry, low quality, low resolution, distorted, deformed, ugly, "
        "bad anatomy, extra limbs, watermark, text, logo, oversaturated, "
        "plastic, doll, unrealistic, airbrushed",
        max_length=1000,
    )
    width:               int   = Field(1024, ge=256, le=2048, description="Width in pixels (multiple of 8). Use 1024 for SDXL, 512 for SD 1.x")
    height:              int   = Field(1024, ge=256, le=2048, description="Height in pixels (multiple of 8). Use 1024 for SDXL, 512 for SD 1.x")
    num_inference_steps: int   = Field(40,   ge=10,  le=100,  description="Base denoising steps")
    refiner_steps:       int   = Field(20,   ge=5,   le=50,   description="Refiner img2img steps")
    refiner_strength:    float = Field(0.35, ge=0.1, le=0.9,  description="Refiner denoising strength (lower = subtler)")
    guidance_scale:      float = Field(5.0,  ge=1.0, le=20.0, description="CFG scale. 5-6 for SDXL photorealism, 7-8 for SD 1.x")
    upscale_factor:      float = Field(2.0,  ge=1.0, le=4.0,  description="Upscale multiplier")
    seed: Optional[int] = Field(None, description="Fixed seed for reproducibility")


class JobAccepted(BaseModel):
    job_id:     str
    status:     str = "queued"
    queue_pos:  int
    status_url: str


class JobStatus(BaseModel):
    job_id:      str
    status:      str  # queued | processing | completed | failed | blocked
    stage:       str
    queue_pos:   int
    queued_at:   str
    started_at:  Optional[str] = None
    finished_at: Optional[str] = None
    result:      Optional[Dict[str, Any]] = None
    error:       Optional[str] = None  # message for failed / blocked


class GenerationResponse(BaseModel):
    image_base64:   str       = Field(..., description="Base64-encoded PNG")
    prompt:         str
    seed:           int
    width:          int
    height:         int
    stages_applied: List[str] = Field(..., description="Pipeline stages that executed")


# â”€â”€ Helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def _to_bgr(img: Image.Image) -> np.ndarray:
    """PIL RGB → numpy BGR (for Real-ESRGAN / GFPGAN)."""
    return np.array(img)[:, :, ::-1].copy()


def _to_pil(arr: np.ndarray) -> Image.Image:
    """numpy BGR → PIL RGB."""
    return Image.fromarray(arr[:, :, ::-1].copy())


def _build_watermark_stamp(logo_path: str, logo_height_px: int) -> Image.Image:
    """
    Build the reusable watermark stamp: [logo icon] [App Name text].
    Returns an RGBA image sized to fit, with WATERMARK_OPACITY baked in.
    """
    from PIL import ImageDraw, ImageFont

    # ── Load & resize logo ────────────────────────────────────────────────────
    if os.path.isfile(logo_path):
        logo = Image.open(logo_path).convert("RGBA")
        ratio = logo_height_px / logo.height
        logo = logo.resize(
            (max(1, int(logo.width * ratio)), logo_height_px),
            Image.LANCZOS,
        )
    else:
        # No logo file — create a blank placeholder so text still renders
        logo = Image.new("RGBA", (0, logo_height_px), (0, 0, 0, 0))

    # ── Font ──────────────────────────────────────────────────────────────────
    font_size = max(12, int(logo_height_px * 0.85))
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont
    for font_path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",   # Linux
        "C:/Windows/Fonts/arialbd.ttf",                            # Windows
        "C:/Windows/Fonts/segoeui.ttf",
    ]:
        if os.path.isfile(font_path):
            font = ImageFont.truetype(font_path, font_size)
            break
    else:
        font = ImageFont.load_default()

    # ── Measure text size ─────────────────────────────────────────────────────
    dummy = Image.new("RGBA", (1, 1))
    draw  = ImageDraw.Draw(dummy)
    bbox  = draw.textbbox((0, 0), WATERMARK_APP_NAME, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    gap     = max(6, logo_height_px // 4)  # space between logo and text
    total_w = logo.width + (gap if logo.width else 0) + text_w
    total_h = max(logo_height_px, text_h)

    # ── Compose stamp ─────────────────────────────────────────────────────────
    stamp = Image.new("RGBA", (total_w, total_h), (0, 0, 0, 0))

    # Paste logo (vertically centred)
    if logo.width:
        logo_y = (total_h - logo_height_px) // 2
        stamp.paste(logo, (0, logo_y), logo)

    # Draw text (vertically centred, white with drop-shadow for legibility)
    draw  = ImageDraw.Draw(stamp)
    text_x = logo.width + (gap if logo.width else 0)
    text_y = (total_h - text_h) // 2 - bbox[1]  # correct for baseline offset
    # Shadow
    draw.text((text_x + 1, text_y + 1), WATERMARK_APP_NAME, font=font, fill=(0, 0, 0, 160))
    # Main text
    draw.text((text_x, text_y), WATERMARK_APP_NAME, font=font, fill=(255, 255, 255, 255))

    # ── Apply global opacity ──────────────────────────────────────────────────
    r, g, b, a = stamp.split()
    a = a.point(lambda v: int(v * WATERMARK_OPACITY / 255))
    stamp = Image.merge("RGBA", (r, g, b, a))

    return stamp


def _apply_watermark(image: Image.Image) -> Image.Image:
    """Composite the cached watermark stamp onto the bottom-right of image."""
    global _watermark_stamp
    if not ENABLE_WATERMARK or _watermark_stamp is None:
        return image

    # Rebuild stamp if image is a different size to what it was built for
    target_h = max(20, int(image.height * WATERMARK_SCALE))
    if _watermark_stamp.height != target_h:
        _watermark_stamp = _build_watermark_stamp(WATERMARK_LOGO_PATH, target_h)

    stamp = _watermark_stamp
    pad   = WATERMARK_PADDING
    x = image.width  - stamp.width  - pad
    y = image.height - stamp.height - pad

    base = image.convert("RGBA")
    base.paste(stamp, (x, y), stamp)
    return base.convert("RGB")


# â”€â”€ Routes â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "device": DEVICE,
        "stages": {
            "sd_base":        base_pipe       is not None,
            "refiner":        refiner_pipe    is not None,
            "upscaler":       upsampler       is not None,
            "face_restore":   face_restorer   is not None,
            "nudity_filter":  nude_detector   is not None,
            "watermark":      ENABLE_WATERMARK and _watermark_stamp is not None,
        },
        "nudity_threshold": NUDITY_THRESHOLD if ENABLE_NUDITY_FILTER else None,
    }


def _run_pipeline_sync(job_id: str, request: GenerationRequest) -> Dict[str, Any]:
    """Blocking pipeline – runs inside ThreadPoolExecutor."""
    def _update(stage: str) -> None:
        jobs[job_id]["stage"] = stage
        logger.info(f"[{job_id}] {stage}")

    if base_pipe is None:
        raise RuntimeError("Pipeline not loaded yet.")

    seed = request.seed if request.seed is not None else int(
        torch.randint(0, 2**32 - 1, (1,)).item()
    )
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    stages_applied: List[str] = []

    # Detect if the loaded pipeline is SDXL to apply the right prompt style
    is_xl = "XL" in type(base_pipe).__name__
    if is_xl:
        quality_suffix = (
            ", RAW photo, realistic, hyperrealistic, photorealistic, "
            "ultra-detailed, sharp focus, cinematic lighting, "
            "shot on Sony A7R IV, 85mm lens, f/1.4, natural skin texture"
        )
    else:
        quality_suffix = (
            ", highly detailed, photorealistic, 8k, sharp focus, professional photography"
        )
    enhanced_prompt = request.prompt + quality_suffix

    try:
        _update(f"Stage 1/4 — SD Base generation (seed={seed})")
        base_result = base_pipe(
            prompt=enhanced_prompt,
            negative_prompt=request.negative_prompt,
            width=request.width,
            height=request.height,
            num_inference_steps=request.num_inference_steps,
            guidance_scale=request.guidance_scale,
            generator=generator,
        )
        image: Image.Image = base_result.images[0]
        stages_applied.append("sd_base")

        if refiner_pipe is not None:
            _update(f"Stage 2/4 — Img2Img refiner (strength={request.refiner_strength})")
            refiner_generator = torch.Generator(device=DEVICE).manual_seed(seed)
            refiner_result = refiner_pipe(
                prompt=enhanced_prompt,
                negative_prompt=request.negative_prompt,
                image=image,
                strength=request.refiner_strength,
                num_inference_steps=request.refiner_steps,
                guidance_scale=request.guidance_scale,
                generator=refiner_generator,
            )
            image = refiner_result.images[0]
            stages_applied.append("refiner")

        if upsampler is not None and request.upscale_factor > 1.0:
            _update(f"Stage 3/4 — Real-ESRGAN upscale ×{request.upscale_factor}")
            out_bgr, _ = upsampler.enhance(_to_bgr(image), outscale=request.upscale_factor)
            image = _to_pil(out_bgr)
            stages_applied.append(f"upscaler_x{request.upscale_factor}")

        if face_restorer is not None:
            _update("Stage 4/4 — GFPGAN face restoration")
            _, _, restored_bgr = face_restorer.enhance(
                _to_bgr(image),
                has_aligned=False,
                only_center_face=False,
                paste_back=True,
            )
            if restored_bgr is not None:
                image = _to_pil(restored_bgr)
            stages_applied.append("face_restore")

        # ── Nudity check (runs last, after all enhancement stages) ────────────
        if nude_detector is not None:
            _update("Nudity check")
            # Write image to a temp buffer; NudeNet needs a file-like path or bytes
            tmp_buf = io.BytesIO()
            image.save(tmp_buf, format="PNG")
            detections = nude_detector.detect(tmp_buf.getvalue())
            # Each detection: {"class": str, "score": float, "box": [x,y,w,h]}
            violations = [
                d for d in detections
                if d["class"] in _EXPLICIT_LABELS and d["score"] >= NUDITY_THRESHOLD
            ]
            if violations:
                top = max(violations, key=lambda d: d["score"])
                logger.warning(
                    f"[{job_id}] Nudity blocked: {top['class']} confidence={top['score']:.2f}"
                )
                raise _NudityBlockedError(
                    f"Nudity detected ({top['class']}: {top['score']*100:.0f}%)"
                )

    except _NudityBlockedError:
        raise  # re-raise so the worker can set status='blocked'
    except Exception as exc:
        logger.error(f"[{job_id}] Pipeline failed: {exc}", exc_info=True)
        raise

    # ── Watermark ─────────────────────────────────────────────────────────────
    image = _apply_watermark(image)

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    out_w, out_h = image.size

    return {
        "image_base64":   base64.b64encode(buf.getvalue()).decode(),
        "prompt":         request.prompt,
        "seed":           seed,
        "width":          out_w,
        "height":         out_h,
        "stages_applied": stages_applied,
    }


@app.post("/generate", response_model=JobAccepted, status_code=202)
async def generate_image(request: GenerationRequest):
    if base_pipe is None:
        raise HTTPException(status_code=503, detail="Pipeline not loaded yet.")
    if request.width % 8 != 0 or request.height % 8 != 0:
        raise HTTPException(status_code=400, detail="Width and height must be multiples of 8.")

    job_id = str(uuid.uuid4())
    queue_pos = _job_queue.qsize() + 1  # position behind any currently-processing job
    jobs[job_id] = {
        "status":      "queued",
        "stage":       "Waiting in queue",
        "queue_pos":   queue_pos,
        "queued_at":   datetime.now(timezone.utc).isoformat(),
        "started_at":  None,
        "finished_at": None,
        "result":      None,
        "error":       None,
    }
    await _job_queue.put((job_id, request))
    logger.info(f"Job {job_id} queued (position {queue_pos})")
    return JobAccepted(
        job_id=job_id,
        queue_pos=queue_pos,
        status_url=f"/status/{job_id}",
    )


@app.get("/status/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return JobStatus(
        job_id=job_id,
        status=job["status"],
        stage=job["stage"],
        queue_pos=job["queue_pos"],
        queued_at=job["queued_at"],
        started_at=job["started_at"],
        finished_at=job["finished_at"],
        result=job["result"],
        error=job["error"],
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})
