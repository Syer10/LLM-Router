# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.4.4] - 2026-12-16

### Fixed

- **Freeing a llama.cpp GPU no longer hammers the server with unload requests** — the server's `/models/unload` is asynchronous: it answers `200` right away, but the model keeps reporting `loaded` until its process exits. `LlamaCPP.FreeGPU` re-discovered and re-sent the unload immediately on every such iteration (it only paced refused/loading cases), so the server logged `stopping model instance` over and over while the model was still stopping. Unloads now use the server's synchronous form (`POST /models/unload?wait=1`, which blocks until the model is gone; older servers ignore the parameter), and the retry loop paces every re-check at 2s.

## [1.4.3] - 2026-12-14

### Fixed

- **Unloading a loading model no longer force-kills the in-flight load** — llama.cpp's `/models/unload` answers a loading model with `400 "model is not running"` and force-kills the load; FreeGPU's retry loop was force-killing fresh loads over and over (every in-flight request got `500 failed to load`). `LlamaCPP.FreeGPU` now leaves loading models alone until the load settles, then unloads once.
- **Koboldcpp's unload is re-sent until it lands** — koboldcpp's API is single-threaded: while it is generating, an unload request is not read (and the send itself can time out), so the router waited out the full 60s and gave up, leaving the model loaded. `KoboldCPP.FreeGPU` now logs send failures and re-sends the unload on each poll, so it lands as soon as the backend frees up, within the same bounded wait.

## [1.4.2] - 2026-12-14

### Changed

- **Requests to one backend wait for another backend's model load** — a backend loading a model is unresponsive (its API is down mid-load), so its GPU could not be freed and two models would contend for VRAM. The request path (and `POST /admin/load` for llama.cpp) now opens a load window around a forward that will make the backend load, and other backends' requests wait for open windows. Koboldcpp windows cover the whole request (its API is single-threaded), llama.cpp windows cover the load, and an owned process's start counts as a load. The wait is bounded by `swap_timeout` — repurposed for this; it was legacy and unused. A client that cancels during the wait ends its request (nothing is freed); a client that cancels mid-load hands the load window to a poller that keeps it open until the backend answers again, so other backends still wait for the load instead of contending with it.

### Fixed

- **A llama.cpp model still loading no longer keeps the VRAM after the GPU is freed for another backend** — freeing the GPU could hit `400 "model is not running"` when the model was mid-load: the unload was refused, the load finished right after, and the next model contended with it for VRAM. `LlamaCPP.FreeGPU` now refreshes the server's model status before acting (the tracked status can be minutes stale, since discovery is periodic) and waits for a loading model to settle, then unloads it, up to a 60s deadline. The request path (`freeOtherGPU`) also refreshes each backend before checking whether it holds the GPU, like the admin path already did — a backend that died since the last discovery is no longer pointlessly "released" (and no longer blocks the request for the unload timeout).

## [1.4.1] - 2026-12-06

### Added

- **Global unload** — `POST /admin/unload` accepts `{"all": true}` to free every GPU backend in one call: koboldcpp and llama.cpp backends unload their models (processes stay up), owned command backends stop their processes, remote backends are skipped. Best-effort — one backend failing does not stop the others — and the response lists every GPU backend's outcome. Jobs are untouched; they only run while the GPU is idle.

## [1.4.0] - 2026-12-05

### Added

- **Down detection with periodic re-checking** — a backend that goes down (unreachable at startup, or dead while serving) is marked `unhealthy` as it happens and re-checked every `health_interval` (new config knob, default 15s) until it answers again; the router logs `backend is up again` and routes to it. An owned process that dies on its own marks the backend `stopped` immediately. The health loop never starts processes — a backend stopped on purpose still comes back on the next request or via the admin API.

### Fixed

- **A dead owned process no longer holds the GPU** — `GPUActive` keys off process liveness instead of the PID record, which persists until an explicit stop. A crashed process was blocking jobs and other backends' model loads forever.

## [1.3.1] - 2026-12-05

### Fixed

- **`POST /admin/load` frees the GPU before loading** — loading a model on one GPU backend now releases every other active GPU backend (koboldcpp unloads its model, an owned process is stopped) and preempts any running job, exactly like the request path. Before, a load left the other backend holding VRAM, so the new model contended with it (or the load failed).

## [1.3.0] - 2026-12-05

### Added

- **Shared model load/unload admin API** — `POST /admin/load` and `POST /admin/unload` work uniformly across every backend type. The target is `{"model": ...}` (resolved like request routing: alias → `backend/model` → bare name) or `{"backend": ...}`. koboldcpp loads/unloads through its own admin API (`reload_config`, passing an `extra_models` `template` as `overrideconfig`); llama.cpp through the server's model API (a backend-level unload frees every loaded model); a command backend is started/stopped — for it the process is the model, so unload stops it; a remote backend gets a 400. The `/v1` request path is unchanged: it stays a pure proxy.

## [1.2.0] - 2026-12-04

### Added

- **`llamacpp` backend type** — wraps one `llama-server` process (single-model or router mode). Discovery uses the server's native `GET /models` (every model with its status in router mode), falling back to the OpenAI `GET /v1/models` endpoint. The server manages its own models; the router stays a pure proxy. `base_url` is the server root (no `/v1`); the default health path is `/health`.
- **`idle_unload` for llamacpp** — after idle time the router unloads the loaded model(s) via the server's model API (frees VRAM, the process stays up and warm), the same stance as koboldcpp. `idle_stop` (owned) still stops the process.
- **llama.cpp model management via the admin API** — `GET /admin/backends/{name}/models` (list with per-model status), `POST .../models/load`, `POST .../models/unload`, and `POST .../models/reload`, which call the server's own model API.
- **Bare model names containing `/`** — a name is treated as `backend/model` only when the part before the first `/` is a known backend, so llama.cpp names like `ggml-org/gemma-3-4b-it-GGUF:Q4_K_M` resolve as bare names (the explicit `backend/name` form still works).

### Changed

- **BREAKING**: `admin_key` (koboldcpp) is renamed to `api_key` — one key field for all backends. For koboldcpp it authenticates both the admin API and the OpenAI endpoints (it must be the server's `--password`/`--adminpassword` when set).
- `UsesGPU` now treats `llamacpp` as a GPU backend by locality (like koboldcpp). A llamacpp backend is active while a model is loaded (not merely while the process runs), so `idle_unload` and GPU arbitration key off loaded models.

### Tests

- llama.cpp discovery (router mode with status, single-model fallback), slash-name resolution and forwarding, admin model management, `FreeGPU` unloading loaded models, and GPU locality.

### Docs

- `README.md` and `config.example.yaml`: documented the `llamacpp` type, its admin endpoints, and slash-name resolution.

## [1.1.0] - 2026-11-23

### Added

- **Idle GPU job scheduler** — cron-scheduled, GPU-intensive commands that run only while the GPU is idle. Per-job `on_busy` (`defer`/`skip`) and `max_wait`; LLM traffic preempts (kills) a running job.
- **Generalized GPU arbitration** — the local GPU is now coordinated across all local backends, inferred from locality (koboldcpp always, plus any `command`/owned backend), not just koboldcpp.
- **`extra_models` for all backends** — declare a model so a command backend can be routed to / aliased before its process has started.
- **Runtime model-name rewriting** — when a resolved model isn't one the backend reports and the backend serves exactly one model, the router rewrites the request to that name.

### Changed

- Owned backends now start on demand (removed `auto_start`); no eager start at boot.
- `idle_unload` is koboldcpp-only (rejected at config load for other types); `idle_stop` frees a command backend's GPU.
- Initial model discovery runs in the background, so the server listens immediately instead of blocking on a slow/unreachable backend.

### Fixed

- koboldcpp concurrency: split the backend mutex so concurrent requests no longer serialize on admin-API calls, and an in-flight idle unload no longer stalls new requests.
- A client cancel during a slow cold-start no longer kills the shared backend process.
- `GET /v1/models/{id}` on a stopped owned backend returns a clear 503 (pointing at the admin start endpoint) instead of a bare 502.
- The `listen` address is validated at config load.

### Removed

- The `/admin/backends/{name}/load` endpoint — redundant with `/start` and unable to load a model under the pure-proxy rule.

### Tests

- Regression test: a client cancel stops the backend stream.

### Docs

- Added `AGENTS.md` with project guidance for AI agents.
- Reflowed `README.md` and `AGENTS.md` prose to natural (non-hard-wrapped) lines.

## [1.0.0] - 2026-11-22

### Added

- Initial release.
- OpenAI-compatible transparent proxy router: routes any path under `/v1` (or the root) to a backend based on the `model` field.
- Model resolution: `aliases` → `backend/model` → bare name (first backend in config order that lists it).
- Model discovery from the backends themselves (koboldcpp admin API, OpenAI `/v1/models`), not static config.
- `koboldcpp` and `openai` backends.
- Process management: own a backend's process (spawn, wait for health, restart on demand, kill the process tree) or attach to an existing instance.
- API-key auth (`Authorization: Bearer` or `x-api-key`); `/health` stays open; open when no keys are set.
- `idle_unload` to free koboldcpp VRAM after idle time.
- Streaming (SSE) passthrough and the full OpenAI surface.
- Admin API for backend state, logs, start/stop/unload, and discovery.
- CI (vet, build, test) and release workflows; MPL-2.0 license.

[1.1.0]: https://github.com/Syer10/LLM-Router/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/Syer10/LLM-Router/releases/tag/v1.0.0
