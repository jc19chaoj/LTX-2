# LTX-2 Video Generation Service

Long-running HTTP wrapper around `DistilledPipeline` that keeps model weights
resident in unified GPU memory between requests. First request pays the
cold-load cost (~500 s). Subsequent requests at the same resolution reuse the
loaded weights and finish in ~25–40 s.

**Platform tested:** NVIDIA GB10 (Grace-Blackwell, 128 GB unified memory).
`persist_tier=safe` keeps transformer + Gemma + upsampler + video/audio
decoders resident; peak working set is ≈108 GB for 512×384×121 jobs.

**Planning reference:** `.omc/plans/video-generation-service-docker.md`

## Quickstart

```bash
# Build the image (one-time, ~1 min on top of the c6sneaky/ltx2 base)
docker compose -f docker/service/docker-compose.yml build

# Start the service (detached)
docker compose -f docker/service/docker-compose.yml up -d

# Watch the logs while the pipeline warms up
docker logs -f ltx2-service

# The /healthz endpoint is live within ~10 s, but the first /v1/jobs call
# still triggers lazy model loads (~500 s on GB10).
curl -s http://127.0.0.1:8000/healthz | python -m json.tool

# Submit a 5-second 512×384 @ 24 fps video
curl -X POST http://127.0.0.1:8000/v1/jobs \
  -H 'content-type: application/json' \
  -d '{
        "prompt": "a cat walking across a sunlit kitchen, soft morning light, photorealistic",
        "height": 384, "width": 512,
        "num_frames": 121, "frame_rate": 24,
        "seed": 42
      }'
# → 202 {"job_id": "...", "status": "queued", "status_url": "/v1/jobs/..."}

# Poll until status == "done"
curl -s http://127.0.0.1:8000/v1/jobs/<job_id> | python -m json.tool

# Download the mp4
curl -o out.mp4 http://127.0.0.1:8000/v1/jobs/<job_id>/video
```

Generated mp4s also land on the host at `${LTX_OUTPUTS_DIR}/<job_id>.mp4`
(default: `.omc/artifacts/videos/<job_id>.mp4`). The `video_path` field in the
job status points at the in-container path.

## Performance (GB10, persist_tier=safe)

| Scenario | Wall time | Notes |
|---|---|---|
| First job after `up -d` (cold) | ~500 s | Loads Gemma, transformer, upsampler, decoders on first `__call__`. |
| Subsequent jobs, same resolution | ~25–40 s | Weights resident; only denoise + VAE decode run. |
| Changing resolution | +0–10 s | Re-tiles; weights still reused. |

Observed peak host RAM use during a cold 512×384×121 job: ~108 GB of 121 GB
available. Stay below ~640×384×121 per job unless you have swap or a larger
memory budget.

## Job request schema

See `ltx_pipelines.service.models.JobRequest` for full validation. The
important constraints:

| Field | Type | Constraint |
|---|---|---|
| `prompt` | `str` | 1–4096 chars |
| `height` | `int` | > 0 and `% 64 == 0` |
| `width` | `int` | > 0 and `% 64 == 0` |
| `num_frames` | `int` | `% 8 == 1` (valid: 1, 9, 17, …, 121, …) |
| `frame_rate` | `float` | > 0 |
| `seed` | `int` | any |
| `enhance_prompt` | `bool` | default `false` |

Requests that violate these return HTTP 422 with the failing field.

## Configuration

### Host-side overrides (`docker/service/.env`, next to `docker-compose.yml`)

| Variable | Default | Purpose |
|---|---|---|
| `LTX_MODELS_DIR` | `/home/robin/models` | Host dir mounted at `/models` (read-only). Must contain `LTX-2.3/` and the Gemma dir. |
| `LTX_OUTPUTS_DIR` | `.omc/artifacts/videos` under the repo | Host dir for generated mp4s. |
| `LTX_WORKSPACE_DIR` | repo root | Bind-mounted source tree at `/workspace` (read-only). Edits on the host take effect on the next container restart. |
| `LTX_SERVICE_PORT` | `8000` | Host port to expose. |

### Service-level knobs (set via `environment:` in `docker-compose.yml`)

| Variable | Default | Notes |
|---|---|---|
| `LTX_SERVICE_DISTILLED_CHECKPOINT_PATH` | `/models/LTX-2.3/ltx-2.3-22b-distilled.safetensors` | Required for DistilledPipeline. |
| `LTX_SERVICE_SPATIAL_UPSAMPLER_PATH` | `/models/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.0.safetensors` | Stage-2 spatial upsampler. |
| `LTX_SERVICE_GEMMA_ROOT` | `/models/gemma-3-12b-it-qat-q4_0-unquantized` | Gemma 3-12B text encoder directory. |
| `LTX_SERVICE_PERSIST_TIER` | `safe` | `none` / `transformer` / `safe` / `all`. `safe` is the right default on GB10; `all` also pins `ImageConditioner` but pushes peak RAM past what 128 GB unified memory tolerates. |
| `LTX_SERVICE_QUEUE_DEPTH` | `16` | Max pending jobs. Returns 429 once full. |
| `LTX_SERVICE_OUTPUTS_DIR` | `/outputs` | In-container path where mp4s are written; bind-mounted from `LTX_OUTPUTS_DIR`. |
| `LTX_SERVICE_HOST` / `LTX_SERVICE_PORT` | `0.0.0.0` / `8000` | uvicorn bind. |

## API

| Endpoint | Method | Purpose |
|---|---|---|
| `/healthz` | GET | Liveness + counters (`pipeline_ready`, queue depth, jobs served). |
| `/metrics` | GET | JSON snapshot: queue size, jobs_queued/completed/failed, last phase timings. |
| `/v1/jobs` | POST | Submit a `JobRequest` (schema above). Returns `{job_id, status_url}`. 429 when queue is full. |
| `/v1/jobs/{id}` | GET | Current status: `queued` / `running` / `done` / `failed` and `phase_timings_s`. |
| `/v1/jobs/{id}/video` | GET | Downloads the mp4 once `status == "done"`. 404 until then. |

## Operations

```bash
# Tail logs
docker logs -f ltx2-service

# Metrics
curl -s http://127.0.0.1:8000/metrics | python -m json.tool

# Stop (gracefully — `stop_grace_period: 120s` lets the in-flight job finish)
docker compose -f docker/service/docker-compose.yml down

# Restart (keeps the image cache; weights reload on next first-job)
docker compose -f docker/service/docker-compose.yml restart
```

Code changes under `packages/ltx-pipelines/src/ltx_pipelines/` take effect on
container restart (bind-mount, no rebuild). Dependency changes in the
Dockerfile require a `build`.

## Why a single worker?

One GPU, one resident pipeline. Concurrent generation serialises behind the
transformer anyway; the in-process `asyncio.Queue` orders pending jobs and
returns 429 when it's full. Run multiple replicas (multi-GPU) via independent
containers on different ports if you need parallelism.

## Troubleshooting

- **`/healthz` never flips `pipeline_ready: true`** — `pipeline_ready` is set
  as soon as the adapter is constructed (~10 s). Model loading is lazy and
  happens on the first `/v1/jobs` call. Watch `docker logs -f ltx2-service`
  for `PromptEncoder.text_encoder: building model…` / `DiffusionStage:
  building transformer…` to see cold-load progress.
- **First job OOMs the container (exit code 137 or silent restart)** — the
  container is running without the `torch.inference_mode()` guard in the
  adapter, so autograd tracks intermediate tensors during weight load and
  pushes peak RAM past 121 GB on GB10. The fix is in
  `packages/ltx-pipelines/src/ltx_pipelines/service/pipeline_adapter.py`; make
  sure you are running the current source tree and restart the container.
- **429 on POST** — the queue is full. Wait for a running job to finish or
  raise `LTX_SERVICE_QUEUE_DEPTH`.
- **CUDA OOM mid-denoise** — reduce `height`/`width`/`num_frames`, or switch
  `LTX_SERVICE_PERSIST_TIER` from `all` to `safe` (or `transformer`) to free
  VAE decoders between jobs at the cost of a few seconds per call.
- **Cache fragmentation after many jobs** — restart the container. The
  `restart: unless-stopped` policy in `docker-compose.yml` brings it back
  automatically after any crash.

## What's inside

- `Dockerfile` — extends `c6sneaky/ltx2:latest`, installs `fastapi`,
  `uvicorn`, `pydantic`, `transformers<5` (Gemma3 compat), and sets CUBLASLT
  tuning env vars.
- `docker-compose.yml` — wires up GPU reservations, unified-memory-friendly
  `ipc: host` + `memlock: -1` ulimits, bind mounts for models/outputs/source.
- `entrypoint.sh` → `scripts/serve.py` → `ltx_pipelines.service.app:app`
  (FastAPI) → `GeneratorWorker` (`asyncio.Queue` + `anyio.to_thread.run_sync`)
  → `DistilledPipelineAdapter` → `DistilledPipeline`.
