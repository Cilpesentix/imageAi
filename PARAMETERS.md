# API Parameters Reference

This document explains every parameter accepted by the API and every environment variable used to configure the server.

---

## POST /generate — Request Body Parameters

These are the JSON fields you send when submitting an image generation request.

---

### `prompt`
| | |
|---|---|
| **Type** | `string` |
| **Required** | Yes |
| **Max length** | 1000 characters |

The main text description of the image you want to generate.

**Tips:**
- Be specific and descriptive. More detail = better results.
- Mention style, lighting, composition, and subject.

**Example:**
```json
"prompt": "a portrait of an astronaut on Mars, golden hour lighting, cinematic, detailed"
```

---

### `negative_prompt`
| | |
|---|---|
| **Type** | `string` |
| **Required** | No |
| **Default** | `"blurry, low quality, distorted, deformed, ugly, bad anatomy, extra limbs, watermark, text, logo, oversaturated, flat, cartoon"` |

Things you **don't** want in the image. The model steers away from these.

**Example:**
```json
"negative_prompt": "blurry, watermark, text, cartoon"
```

---

### `width`
| | |
|---|---|
| **Type** | `integer` |
| **Required** | No |
| **Default** | `512` |
| **Range** | `256` – `1024` (must be a multiple of 8) |

Width of the generated image in pixels before upscaling.

**Note:** Use `512` for SD 1.x models (default). Use `1024` for SDXL and SD 3.5 models — they were trained at that resolution and produce poor results at 512.

---

### `height`
| | |
|---|---|
| **Type** | `integer` |
| **Required** | No |
| **Default** | `512` |
| **Range** | `256` – `1024` (must be a multiple of 8) |

Height of the generated image in pixels before upscaling. Use `1024` when using SDXL or SD 3.5 models.

---

### `num_inference_steps`
| | |
|---|---|
| **Type** | `integer` |
| **Required** | No |
| **Default** | `40` |
| **Range** | `10` – `100` |

Number of denoising steps the **base** Stable Diffusion model takes. More steps = finer detail, but also longer generation time.

| Steps | Quality | Speed |
|-------|---------|-------|
| 10–20 | Draft / fast preview | Very fast |
| 30–50 | Good quality (default range) | Moderate |
| 60–100 | High quality, diminishing returns above 60 | Slow |

---

### `refiner_steps`
| | |
|---|---|
| **Type** | `integer` |
| **Required** | No |
| **Default** | `20` |
| **Range** | `5` – `50` |

Number of denoising steps the **Img2Img refiner** takes on the base image. Only used when `ENABLE_REFINER=true` on the server.

---

### `refiner_strength`
| | |
|---|---|
| **Type** | `float` |
| **Required** | No |
| **Default** | `0.35` |
| **Range** | `0.1` – `0.9` |

How much the refiner is allowed to change the base image.

| Value | Effect |
|-------|--------|
| `0.1` – `0.2` | Very subtle refinement, mostly sharpens |
| `0.3` – `0.4` | Balanced — default sweet spot |
| `0.5` – `0.7` | Heavy refinement, may alter composition |
| `0.8` – `0.9` | Almost re-generates the image |

---

### `guidance_scale`
| | |
|---|---|
| **Type** | `float` |
| **Required** | No |
| **Default** | `7.5` |
| **Range** | `1.0` – `20.0` |

How strictly the model follows your prompt (Classifier-Free Guidance scale).

| Value | Effect |
|-------|--------|
| `1` – `4` | Very creative, loosely follows prompt |
| `6` – `9` | Good balance between creativity and accuracy |
| `10` – `15` | Closely follows the prompt, less creativity |
| `15`+ | Over-saturated, may look unnatural |

---

### `upscale_factor`
| | |
|---|---|
| **Type** | `float` |
| **Required** | No |
| **Default** | `2.0` |
| **Range** | `1.0` – `8.0` |

Multiplier applied by the Real-ESRGAN upscaler after generation. Only applies when `ENABLE_UPSCALER=true` on the server.

| Value | Description | Output size (from 512px base) |
|-------|-------------|-------------------------------|
| `1.0` | No upscaling | 512 × 512 |
| `2.0` | 2× upscale (default) | 1024 × 1024 |
| `4.0` | 4× upscale (2K-ish) | 2048 × 2048 |
| `8.0` | 8× upscale (4K) | 4096 × 4096 — very slow |

---

### `seed`
| | |
|---|---|
| **Type** | `integer` or `null` |
| **Required** | No |
| **Default** | `null` (random) |

Random seed for reproducibility. Using the same seed + same prompt + same parameters produces the same image every time.

**Use cases:**
- Leave as `null` for unique images every request.
- Set a fixed value when you want to iterate on a prompt while keeping everything else constant.

---

## GET /status/{job_id} — Response Fields

| Field | Type | Description |
|-------|------|-------------|
| `job_id` | string | Unique identifier for this job (UUID) |
| `status` | string | Current state: `queued`, `processing`, `completed`, `failed`, `blocked` |
| `stage` | string | Human-readable description of current pipeline stage |
| `queue_pos` | integer | Position in the queue (0 = currently processing, 1 = next, etc.) |
| `queued_at` | string | ISO-8601 UTC timestamp when job was accepted |
| `started_at` | string / null | ISO-8601 UTC timestamp when processing began |
| `finished_at` | string / null | ISO-8601 UTC timestamp when job completed or failed |
| `result` | object / null | Full image output — only present when `status == "completed"` |
| `error` | string / null | Error / block reason — only present when `status == "failed"` or `"blocked"` |

### `result` object (when completed)

| Field | Type | Description |
|-------|------|-------------|
| `image_base64` | string | PNG image encoded as Base64. Decode and save as `.png`. |
| `prompt` | string | The original prompt used |
| `seed` | integer | The seed used (useful to reproduce the image) |
| `width` | integer | Final image width in pixels (after upscaling) |
| `height` | integer | Final image height in pixels (after upscaling) |
| `stages_applied` | array of strings | Which pipeline stages ran, e.g. `["sd_base", "refiner", "upscaler_x2.0", "face_restore"]` |

### Status values explained

| Status | Meaning |
|--------|---------|
| `queued` | Job is waiting. `queue_pos` tells you your position. |
| `processing` | Job is actively running. `stage` shows which pipeline step is happening. |
| `completed` | Done. Image is in `result.image_base64`. |
| `failed` | Pipeline crashed. Reason is in `error`. |
| `blocked` | Image was generated but blocked by the nudity filter. `error` shows the detected class and confidence. |

---

## Server Environment Variables (.env)

These are set once on the server and control global pipeline behaviour.

---

### `MODEL_ID`
| | |
|---|---|
| **Default** | `runwayml/stable-diffusion-v1-5` |

HuggingFace model ID for the base Stable Diffusion model. The model is downloaded automatically on first startup.

**Other options:**
- `stabilityai/stable-diffusion-2-1`
- `prompthero/openjourney`
- Any SD 1.x-compatible model on HuggingFace Hub

---

### `HF_TOKEN`
| | |
|---|---|
| **Default** | *(empty)* |

Your HuggingFace access token. Required for gated models (e.g. `meta-llama/...`). Get yours at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).

Not needed for publicly available models like `runwayml/stable-diffusion-v1-5`.

---

### `ENABLE_REFINER`
| | |
|---|---|
| **Values** | `true` / `false` |
| **Default** | `true` |

Enables the Img2Img refiner pass after the base generation. Adds sharpness and detail. Disable to reduce generation time by ~30%.

---

### `ENABLE_UPSCALER`
| | |
|---|---|
| **Values** | `true` / `false` |
| **Default** | `true` |

Enables the Real-ESRGAN upscaling stage. When disabled, the image is returned at the base resolution (`width × height`). Disable on low-RAM servers.

---

### `ENABLE_FACE_RESTORE`
| | |
|---|---|
| **Values** | `true` / `false` |
| **Default** | `true` |

Enables GFPGAN face restoration for sharper, more realistic faces in portraits. Has no visible effect on non-portrait images. Disable if your use case doesn't involve people/faces.

---

### `ENABLE_NUDITY_FILTER`
| | |
|---|---|
| **Values** | `true` / `false` |
| **Default** | `true` |

Enables NudeNet-based nudity detection on all generated images. When an image exceeds the threshold, the job status is set to `blocked` and no image is returned.

---

### `NUDITY_THRESHOLD`
| | |
|---|---|
| **Type** | `float` |
| **Range** | `0.0` – `1.0` |
| **Default** | `0.5` |

Confidence threshold for the nudity filter. A detection must exceed this value to block the image.

| Value | Behaviour |
|-------|-----------|
| `0.3` | Strict — blocks anything borderline |
| `0.5` | Balanced default |
| `0.7` | Lenient — only blocks obviously explicit content |
| `1.0` | Effectively disables the filter (nothing ever reaches 100%) |

---

### `HIGH_NOISE_FRAC`
| | |
|---|---|
| **Type** | `float` |
| **Range** | `0.0` – `1.0` |
| **Default** | `0.8` |

Internal tuning parameter. Controls the fraction of denoising steps allocated to the base model vs the refiner in composite pipelines. Most users should leave this at `0.8`.

---

## Quick Reference: Example Request

```json
POST /generate
{
  "prompt": "a red fox sitting in a snowy forest, photorealistic, 8k",
  "negative_prompt": "blurry, cartoon, watermark",
  "width": 512,
  "height": 512,
  "num_inference_steps": 40,
  "refiner_steps": 20,
  "refiner_strength": 0.35,
  "guidance_scale": 7.5,
  "upscale_factor": 2.0,
  "seed": null
}
```

**Typical flow:**
1. `POST /generate` → get `job_id` immediately
2. Poll `GET /status/{job_id}` every 2–5 seconds
3. When `status == "completed"`, decode `result.image_base64` and save as PNG
4. If `status == "blocked"`, adjust your prompt and retry
