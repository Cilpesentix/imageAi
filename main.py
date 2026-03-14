import io
import os
import base64
import logging
from typing import List, Optional

import numpy as np
import torch
from PIL import Image

# Compatibility shim: diffusers â‰¤0.33 imports FLAX_WEIGHTS_NAME removed in transformers 5.x
import transformers.utils as _tu
if not hasattr(_tu, "FLAX_WEIGHTS_NAME"):
    _tu.FLAX_WEIGHTS_NAME = "flax_model.msgpack"

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionImg2ImgPipeline,
    DPMSolverMultistepScheduler,
)
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# â”€â”€ Config â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
BASE_MODEL_ID       = os.getenv("MODEL_ID",         "runwayml/stable-diffusion-v1-5")
HF_TOKEN            = os.getenv("HF_TOKEN")
DEVICE              = "cuda" if torch.cuda.is_available() else "cpu"
TORCH_DTYPE         = torch.float16 if DEVICE == "cuda" else torch.float32
HIGH_NOISE_FRAC     = float(os.getenv("HIGH_NOISE_FRAC",     "0.8"))
ENABLE_REFINER      = os.getenv("ENABLE_REFINER",      "true").lower() == "true"
ENABLE_UPSCALER     = os.getenv("ENABLE_UPSCALER",     "true").lower() == "true"
ENABLE_FACE_RESTORE = os.getenv("ENABLE_FACE_RESTORE", "true").lower() == "true"

app = FastAPI(
    title="SD Multi-Stage Image Pipeline",
    description="Prompt â†’ SD Base â†’ Img2Img Refiner â†’ Real-ESRGAN Upscaler â†’ GFPGAN Face Restoration",
    version="2.0.0",
)

# â”€â”€ Global pipeline handles â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
base_pipe:    Optional[StableDiffusionPipeline]       = None
refiner_pipe: Optional[StableDiffusionImg2ImgPipeline] = None
upsampler     = None   # RealESRGANer  (set when realesrgan is installed)
face_restorer = None   # GFPGANer      (set when gfpgan is installed)


def load_pipelines() -> None:
    global base_pipe, refiner_pipe, upsampler, face_restorer

    # â”€â”€ Stage 1: SD Base â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    logger.info(f"[1/4] Loading base model '{BASE_MODEL_ID}' on {DEVICE}...")
    base_pipe = StableDiffusionPipeline.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=TORCH_DTYPE,
        safety_checker=None,
        requires_safety_checker=False,
        token=HF_TOKEN or None,
    )
    base_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        base_pipe.scheduler.config, use_karras_sigmas=True
    )
    base_pipe = base_pipe.to(DEVICE)
    if DEVICE == "cuda":
        base_pipe.enable_attention_slicing()
    logger.info("[1/4] Base model ready.")

    # â”€â”€ Stage 2: Img2Img Refiner (reuses components from base â€” zero extra RAM)
    if ENABLE_REFINER:
        logger.info("[2/4] Building img2img refiner (shares base model weights)...")
        refiner_pipe = StableDiffusionImg2ImgPipeline(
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
        logger.info("[2/4] Refiner ready.")
    else:
        logger.info("[2/4] Refiner disabled (ENABLE_REFINER=false).")

    # â”€â”€ Stage 3: Real-ESRGAN Upscaler â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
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
            logger.warning("[3/4] realesrgan not installed â€” upscaler skipped. Run: pip install realesrgan")
    else:
        logger.info("[3/4] Upscaler disabled (ENABLE_UPSCALER=false).")

    # â”€â”€ Stage 4: GFPGAN Face Restorer â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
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
            logger.warning("[4/4] gfpgan not installed â€” face restoration skipped. Run: pip install gfpgan")
    else:
        logger.info("[4/4] Face restorer disabled (ENABLE_FACE_RESTORE=false).")

    logger.info("All pipeline stages initialised.")


@app.on_event("startup")
async def startup_event() -> None:
    load_pipelines()


# â”€â”€ Schemas â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
class GenerationRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1000, description="Text prompt")
    negative_prompt: Optional[str] = Field(
        "blurry, low quality, distorted, deformed, ugly, bad anatomy, "
        "extra limbs, watermark, text, logo, oversaturated, flat, cartoon",
        max_length=1000,
    )
    width:               int   = Field(512,  ge=256, le=1024, description="Width in pixels (multiple of 8)")
    height:              int   = Field(512,  ge=256, le=1024, description="Height in pixels (multiple of 8)")
    num_inference_steps: int   = Field(40,   ge=10,  le=100,  description="Base denoising steps")
    refiner_steps:       int   = Field(20,   ge=5,   le=50,   description="Refiner img2img steps")
    refiner_strength:    float = Field(0.35, ge=0.1, le=0.9,  description="Refiner denoising strength (lower = subtler)")
    guidance_scale:      float = Field(7.5,  ge=1.0, le=20.0)
    upscale_factor:      float = Field(2.0,  ge=1.0, le=8.0,  description="Upscale multiplier (4.0=2K, 8.0=4K from 512px base)")
    seed: Optional[int] = Field(None, description="Fixed seed for reproducibility")


class GenerationResponse(BaseModel):
    image_base64:   str       = Field(..., description="Base64-encoded PNG")
    prompt:         str
    seed:           int
    width:          int
    height:         int
    stages_applied: List[str] = Field(..., description="Pipeline stages that executed")


# â”€â”€ Helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def _to_bgr(img: Image.Image) -> np.ndarray:
    """PIL RGB â†’ numpy BGR (for Real-ESRGAN / GFPGAN)."""
    return np.array(img)[:, :, ::-1].copy()


def _to_pil(arr: np.ndarray) -> Image.Image:
    """numpy BGR â†’ PIL RGB."""
    return Image.fromarray(arr[:, :, ::-1].copy())


# â”€â”€ Routes â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "device": DEVICE,
        "stages": {
            "sd_base":      base_pipe       is not None,
            "refiner":      refiner_pipe    is not None,
            "upscaler":     upsampler       is not None,
            "face_restore": face_restorer   is not None,
        },
    }


@app.post("/generate", response_model=GenerationResponse)
async def generate_image(request: GenerationRequest):
    if base_pipe is None:
        raise HTTPException(status_code=503, detail="Pipeline not loaded yet.")
    if request.width % 8 != 0 or request.height % 8 != 0:
        raise HTTPException(status_code=400, detail="Width and height must be multiples of 8.")

    seed = request.seed if request.seed is not None else int(
        torch.randint(0, 2**32 - 1, (1,)).item()
    )
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    stages_applied: List[str] = []

    enhanced_prompt = (
        request.prompt
        + ", highly detailed, photorealistic, 8k, sharp focus, professional photography"
    )

    try:
        # â”€â”€ Stage 1: SD Base â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        logger.info(f"Stage 1 | SD Base | prompt='{request.prompt[:60]}' seed={seed}")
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

        # â”€â”€ Stage 2: Img2Img Refiner â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if refiner_pipe is not None:
            logger.info(f"Stage 2 | Refiner (strength={request.refiner_strength})")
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

        # â”€â”€ Stage 3: Real-ESRGAN Upscaler â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if upsampler is not None and request.upscale_factor > 1.0:
            logger.info(f"Stage 3 | Upscale Ã—{request.upscale_factor}")
            out_bgr, _ = upsampler.enhance(_to_bgr(image), outscale=request.upscale_factor)
            image = _to_pil(out_bgr)
            stages_applied.append(f"upscaler_x{request.upscale_factor}")

        # â”€â”€ Stage 4: GFPGAN Face Restoration â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if face_restorer is not None:
            logger.info("Stage 4 | GFPGAN face restoration")
            _, _, restored_bgr = face_restorer.enhance(
                _to_bgr(image),
                has_aligned=False,
                only_center_face=False,
                paste_back=True,
            )
            if restored_bgr is not None:
                image = _to_pil(restored_bgr)
            stages_applied.append("face_restore")

    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Image generation failed. Check server logs.")

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    out_w, out_h = image.size

    return GenerationResponse(
        image_base64=base64.b64encode(buf.getvalue()).decode(),
        prompt=request.prompt,
        seed=seed,
        width=out_w,
        height=out_h,
        stages_applied=stages_applied,
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})
