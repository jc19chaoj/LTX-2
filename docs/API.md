# LTX-2 Distilled Pipeline — HTTP API Reference

Base URL: `http://localhost:8000`

Interactive docs (Swagger UI): `http://localhost:8000/docs`

---

## Server Startup

The server pre-loads all models into GPU memory at startup. This takes ~20 minutes but only happens once. After that, all generation requests reuse the cached models.

### Docker Compose

```bash
docker compose up ltx-server -d
```

### Manual Launch (inside container)

```bash
python -m ltx_pipelines.server \
  --distilled-checkpoint-path /models/LTX-2.3/ltx-2.3-22b-distilled.safetensors \
  --spatial-upsampler-path /models/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.0.safetensors \
  --gemma-root /models/gemma-3-12b-it-qat-q4_0-unquantized \
  --port 8000
```

### Startup CLI Arguments

| Argument | Required | Default | Description |
|---|---|---|---|
| `--distilled-checkpoint-path` | Yes | — | Path to the LTX-2 distilled model checkpoint (`.safetensors`). |
| `--spatial-upsampler-path` | Yes | — | Path to the spatial upsampler model for 2x latent upscaling. |
| `--gemma-root` | Yes | — | Root directory of Gemma text encoder model files. |
| `--lora PATH [STRENGTH]` | No | — | LoRA model path with optional strength (default 1.0). Repeatable. |
| `--quantization POLICY` | No | — | `fp8-cast` or `fp8-scaled-mm`. Reduces VRAM usage. |
| `--host` | No | `0.0.0.0` | Bind address. |
| `--port` | No | `8000` | Bind port. |
| `--output-dir` | No | `/tmp/ltx-outputs` | Directory where generated videos are saved. |

---

## Endpoints

### `GET /health`

Check whether the server has finished loading models and is ready to accept requests.

**Response** `200 OK`

```json
{
  "status": "ready"
}
```

`status` is `"ready"` when all models are loaded, `"loading"` otherwise.

**Example**

```bash
curl http://localhost:8000/health
```

---

### `POST /generate`

Generate a video from a text prompt. Returns the video file as an MP4 download.

**Request Body** (`application/json`)

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `prompt` | `string` | Yes | — | Text description of the desired video content. |
| `seed` | `int` | No | `10` | Random seed for reproducible generation. |
| `height` | `int` | No | `1024` | Video height in pixels. Must be divisible by 64. |
| `width` | `int` | No | `1536` | Video width in pixels. Must be divisible by 64. |
| `num_frames` | `int` | No | `121` | Number of frames. Must follow `(8 * K) + 1` where K is a non-negative integer. |
| `frame_rate` | `float` | No | `24.0` | Video frame rate (fps). |
| `images` | `ImageInput[]` | No | `[]` | Image conditioning inputs (see below). |
| `enhance_prompt` | `bool` | No | `false` | Use Gemma to automatically enhance the prompt before generation. |
| `output_path` | `string \| null` | No | `null` | Custom output path inside the container. If null, a UUID-named file is created in `--output-dir`. |

**`ImageInput` Object**

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `path` | `string` | Yes | — | Path to the conditioning image (inside the container filesystem). |
| `frame_idx` | `int` | Yes | — | Target frame index for this image (e.g. `0` for first frame). |
| `strength` | `float` | Yes | — | Conditioning strength (0.0 to 1.0). |
| `crf` | `int` | No | `33` | H.264 compression quality for image preprocessing. `0` = lossless. |

**Response** `200 OK`

Content-Type: `video/mp4`

The response body is the raw MP4 file bytes.

**Error Responses**

| Status | Condition |
|---|---|
| `503 Service Unavailable` | Models are still loading at startup. |
| `422 Unprocessable Entity` | Invalid request body (missing/wrong fields). |

---

## Examples

### Basic text-to-video

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "A beautiful sunset over the ocean, waves gently rolling"}' \
  --output sunset.mp4
```

### Custom resolution and seed

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A cat sitting on a windowsill watching rain",
    "seed": 42,
    "height": 768,
    "width": 1024,
    "num_frames": 81
  }' \
  --output cat.mp4
```

### Image-conditioned generation

Use an image as the first frame of the video:

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A person walking through a forest",
    "images": [
      {"path": "/models/my-images/forest.jpg", "frame_idx": 0, "strength": 0.9}
    ]
  }' \
  --output forest.mp4
```

### Multiple image keyframes

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Smooth transition between two scenes",
    "images": [
      {"path": "/models/scene_a.jpg", "frame_idx": 0, "strength": 0.8},
      {"path": "/models/scene_b.jpg", "frame_idx": 120, "strength": 0.8, "crf": 0}
    ],
    "num_frames": 121
  }' \
  --output transition.mp4
```

### Save to a specific path (inside container)

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Fireworks over a city skyline",
    "output_path": "/workspace/outputs/fireworks.mp4"
  }' \
  --output fireworks.mp4
```

### Python client

```python
import requests

response = requests.post(
    "http://localhost:8000/generate",
    json={
        "prompt": "A timelapse of clouds moving over mountains",
        "seed": 123,
        "height": 1024,
        "width": 1536,
        "num_frames": 121,
        "frame_rate": 24.0,
    },
    timeout=600,
)

with open("clouds.mp4", "wb") as f:
    f.write(response.content)
```

---

## Valid Resolutions

Height and width must both be divisible by 64. Common presets:

| Aspect Ratio | Resolution (`width x height`) |
|---|---|
| 3:2 (default) | 1536 x 1024 |
| 16:9 | 1024 x 576 |
| 4:3 | 1024 x 768 |
| 1:1 | 1024 x 1024 |
| 9:16 (portrait) | 576 x 1024 |

## Valid Frame Counts

`num_frames` must follow the formula **(8 * K) + 1** where K >= 0:

`1, 9, 17, 25, 33, 41, 49, 57, 65, 73, 81, 89, 97, 105, 113, 121, ...`

At 24 fps, 121 frames = ~5 seconds of video.
