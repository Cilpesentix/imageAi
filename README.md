# Stable Diffusion Image Generation API

A REST API built with **FastAPI** that generates images from text prompts using Stable Diffusion via the Hugging Face `diffusers` library.

---

## Requirements

- Python 3.10+
- (Recommended) NVIDIA GPU with CUDA for fast inference — CPU works but is very slow

---

## Setup

### 1. Clone / open the project folder

### 2. Create and activate a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install CUDA-enabled PyTorch (skip if CPU-only)

Visit https://pytorch.org/get-started/locally/ for the exact command for your CUDA version.  
Example for CUDA 12.1:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 4. Install remaining dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure environment variables

```bash
copy .env.example .env
```

Edit `.env` to set your desired model:

```
MODEL_ID=stabilityai/stable-diffusion-2-1
```

### 6. Run the API server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The interactive API docs will be available at: http://localhost:8000/docs

---

## API Endpoints

### `GET /health`

Returns the current status of the server and whether the model is loaded.

**Response:**
```json
{
  "status": "ok",
  "model": "stabilityai/stable-diffusion-2-1",
  "device": "cuda",
  "model_loaded": true
}
```

---

### `POST /generate`

Generate an image from a text prompt.

**Request body:**

| Field                | Type    | Default | Description                                      |
|----------------------|---------|---------|--------------------------------------------------|
| `prompt`             | string  | —       | **Required.** Text description of the image      |
| `negative_prompt`    | string  | null    | Things to avoid in the image                     |
| `width`              | int     | 512     | Image width in pixels (multiple of 8, max 1024)  |
| `height`             | int     | 512     | Image height in pixels (multiple of 8, max 1024) |
| `num_inference_steps`| int     | 25      | Denoising steps (higher = better quality, slower)|
| `guidance_scale`     | float   | 7.5     | Prompt adherence strength (1–20)                 |
| `seed`               | int     | null    | Random seed for reproducibility                  |

**Example request:**
```json
{
  "prompt": "A futuristic city skyline at sunset, ultra-detailed, 4k",
  "negative_prompt": "blurry, low quality",
  "width": 512,
  "height": 512,
  "num_inference_steps": 30,
  "guidance_scale": 7.5,
  "seed": 42
}
```

**Response:**
```json
{
  "image_base64": "<base64-encoded PNG>",
  "prompt": "A futuristic city skyline at sunset, ultra-detailed, 4k",
  "seed": 42,
  "width": 512,
  "height": 512
}
```

Decode the base64 string to get the PNG image bytes.

---

## Supported Models

Any Stable Diffusion model on Hugging Face Hub can be used. Popular choices:

| `MODEL_ID`                                    | Description            |
|-----------------------------------------------|------------------------|
| `stabilityai/stable-diffusion-2-1`            | SD 2.1 (default)       |
| `runwayml/stable-diffusion-v1-5`              | SD 1.5 (lighter)       |
| `stabilityai/stable-diffusion-xl-base-1.0`    | SDXL (highest quality, needs more VRAM) |

On first run the model weights (~5 GB) are downloaded and cached automatically.

---

## Notes

- On CPU, generation can take **several minutes** per image. A GPU is strongly recommended.
- SDXL requires at least 8 GB of VRAM.
- The model cache is stored in `~/.cache/huggingface/hub` by default.
