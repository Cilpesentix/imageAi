# How to Change the Stable Diffusion Model

## Step 1 — Choose a Model

Pick one of the tested compatible models below:

| Model ID | Size | Architecture | Quality |
|---|---|---|---|
| `runwayml/stable-diffusion-v1-5` | ~4 GB | SD 1.5 | Baseline (2022) |
| `CompVis/stable-diffusion-v1-4` | ~4 GB | SD 1.5 | Older, lighter |
| `stabilityai/stable-diffusion-xl-base-1.0` | ~7 GB | SDXL | Good — use 1024×1024 |
| `RunDiffusion/Juggernaut-XL-v9` | ~7 GB | SDXL | ⭐ Photorealistic — use 1024×1024 |
| `SG161222/RealVisXL_V4.0` | ~7 GB | SDXL | ⭐ Photorealistic — use 1024×1024 |
| `stabilityai/stable-diffusion-3.5-medium` | ~5 GB | SD 3.5 | ⭐⭐ State-of-art — use 1024×1024 |

> **Tip:** SDXL and SD 3.5 models require `width` and `height` set to **1024** (or multiples of 64 ≥ 1024) for best results. 512×512 will look poor.
>
> Browse more models at https://huggingface.co/models?pipeline_tag=text-to-image

---

## Step 2 — Update `.env`

Open `.env` in the project root and change the `MODEL_ID` line:

```
MODEL_ID=runwayml/stable-diffusion-v1-5
```

Replace `runwayml/stable-diffusion-v1-5` with your chosen model ID. Example:

```
MODEL_ID=CompVis/stable-diffusion-v1-4
```

---

## Step 3 — Restart the Server

Stop the running server (Ctrl+C in its terminal), then start it again:

```powershell
uvicorn main:app --host 0.0.0.0 --port 8000
```

The new model will be **downloaded automatically** on first run and cached for future starts.

---

## Step 4 — Verify

Once you see this in the terminal, the model is loaded and ready:

```
INFO:main:Model loaded successfully.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

Open http://localhost:8000/health and confirm `"model"` shows the new model ID.

---

## Notes

- Models are cached at `C:\Users\<you>\.cache\huggingface\hub\` — you can delete old model folders there to free disk space.
- SDXL (`stabilityai/stable-diffusion-xl-base-1.0`) requires at least **12 GB RAM** to run on CPU and will be very slow without a GPU.
- If a model is **gated** (requires license acceptance), visit its Hugging Face page, click **"Access repository"**, accept the terms, then restart the server.
