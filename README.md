# llm-router

A small OpenAI-compatible LLM router in Go. It sits in front of one or more engines (koboldcpp instances, vLLM, llama.cpp server, LM Studio, remote OpenAI APIs, ...) and routes requests based on the `model` parameter.

- **Model discovery** — model lists come from the backends themselves (koboldcpp admin API / OpenAI `/v1/models`), not from static config. The currently-loaded model is listed by the name koboldcpp reports, so the running model is always requestable.
- **koboldcpp model management** — the router does **not** load or swap models; koboldcpp loads the requested model itself (when nothing is loaded) and does its own model routing. The router's only admin-API model action is *unloading* the model when idle (`/api/admin/reload_config` with `unload_model`), to free VRAM.
- **llama.cpp server (router mode)** — a `llamacpp` backend wraps one `llama-server` process in router mode (many models, loaded/unloaded on demand). The router discovers every model (with its status) from the server's native `GET /models`, forwards requests by the `model` field, and exposes the server's load/unload/reload model API through `/admin`. The server manages its own models; the router stays a pure proxy.
- **Shared load/unload API** — `POST /admin/load` / `POST /admin/unload` give one uniform model load/unload across every backend type: koboldcpp and llama.cpp load/unload through their own admin/model APIs, a command backend's process is started/stopped (for it, the process *is* the model), and a remote backend reports there is nothing to do. `POST /admin/unload` with `{"all": true}` frees every GPU backend in one call. The `/v1` request path stays a pure proxy.
- **Process management** — any backend can be *owned*: the router spawns it, waits for health, restarts it on demand, and kills the whole process tree on idle timeout or shutdown. Omit `command` to attach to an existing instance instead.
- **VRAM-aware idling** — koboldcpp can *unload* its model after idle time (`idle_unload`; the process stays up, VRAM freed); owned backends can be *killed* after idle time (`idle_stop`), which is how a command backend frees the GPU. A top-level `idle_unload` sets that idle time for every GPU backend at once (koboldcpp unloads, command backends stop).
- **GPU arbitration** — the local GPU is a shared resource. A backend is a GPU backend by locality (koboldcpp, or any `command` backend); the router keeps the GPU free by releasing other GPU backends before a model loads, and runs GPU-intensive cron jobs only while the GPU is idle.
- **Streaming** — SSE responses pass through in real time.
- **Full OpenAI surface** — the router is a transparent proxy: *any* path under `/v1` (or at the root, without the prefix) is routed to a backend — `chat/completions`, `completions`, `responses`, `embeddings`, `images`, `audio`, `files`, `moderations`, ... The backend decides which endpoints it actually supports; unsupported ones return the backend's own 404/405.

## Auth

Set `api_keys` in the config to require a key on every `/v1` and `/admin` request (`/health` stays open). Clients send it the usual OpenAI way:

```yaml
api_keys:
  - ${ROUTER_API_KEY}
  - other-key-for-another-client
```

```python
client = OpenAI(base_url="http://127.0.0.1:4000/v1", api_key="ROUTER_API_KEY_VALUE")
```

`Authorization: Bearer <key>` and `x-api-key: <key>` are both accepted. With no keys configured the router is open — fine on localhost, not fine exposed. Keys are compared in constant time.

## Build

```sh
go build -o llm-router .            # native
GOOS=linux GOARCH=amd64 go build -o llm-router .   # for the Linux box
go test ./...
```

## Run

```sh
./llm-router -config config.yaml
```

`-version` prints the build version and exits.

Point any OpenAI client at `http://<host>:4000/v1`:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:4000/v1", api_key="unused")
resp = client.chat.completions.create(model="qwen", messages=[...])
```

## Config

See [config.example.yaml](config.example.yaml). `${VAR}` references are expanded from the environment.

```yaml
listen: 127.0.0.1:4000
refresh_interval: 5m     # model re-discovery period
health_interval: 15s     # re-check cadence for backends marked down (see below)
swap_timeout: 15m        # max wait for another backend's model load before proceeding
max_body_bytes: 104857600  # request-body cap in bytes (default 100 MiB); 413 above it
idle_unload: 30m         # global: free the GPU after this idle time (see below)

backends:
  - name: kobold
    type: koboldcpp
    base_url: http://127.0.0.1:5001
    api_key: ${KCPP_API_KEY}
    idle_unload: 10m     # unload model after idle (process stays up)
    # command: "koboldcpp --device cuda --openai -port 5001"   # <- own the process
    # idle_stop: 1h      # kill the process after idle (owned only)

  - name: vllm
    type: openai
    base_url: http://127.0.0.1:8000/v1
    command: "vllm serve /models/llama-70b --port 8000"
    start_timeout: 20m
    idle_stop: 30m     # stop the process after idle (frees the GPU)
    extra_models:      # declare the model so it can be aliased before it starts
      - name: llama-70b

  # llama.cpp server in router mode: one process, many models, loaded on demand.
  # base_url is the server root (no /v1).
  - name: llama
    type: llamacpp
    base_url: http://127.0.0.1:9931
    command: "llama-server --models-dir /models -port 9931"
    start_timeout: 10m
    idle_unload: 15m   # unload loaded model(s) after idle (process stays warm)
    idle_stop: 1h      # stop the process after idle (frees the GPU)

  - name: openai-cloud
    type: openai
    base_url: https://api.openai.com/v1
    api_key: ${OPENAI_API_KEY}

aliases:
  qwen: kobold/Qwen3.8-27B-Swift.kcppt
  llama: vllm/llama-70b
  gemma: llama/ggml-org/gemma-3-4b-it-GGUF:Q4_K_M   # llama.cpp name keeps its "/"

jobs:
  - name: nightly-train
    schedule: "0 2 * * *"      # cron: 02:00 daily
    command: "python train.py --epochs 1"
    workdir: /opt/train
    timeout: 6h                # max run time (0 = no limit)
    on_busy: defer             # defer (default) = wait for the GPU; skip = drop the run
    max_wait: 2h               # with defer: give up after this long (0 = wait forever)
```

### Backend options

| Option | Applies to | Meaning |
|---|---|---|
| `name`, `type`, `base_url` | all | identity; `type` is `koboldcpp`, `openai`, or `llamacpp`. For `llamacpp`, `base_url` is the server root (no `/v1`); for the others it is the OpenAI root |
| `api_key` | all | Bearer key sent to the backend (llama.cpp `--api-key`); for koboldcpp it also authenticates the admin API and must be the server's `--password`/`--adminpassword` when set |
| `command` | all | **set it to make the router own the process** (spawn/restart/kill); omit to attach |
| `workdir`, `env` | owned | process working dir and extra `KEY=VALUE` env vars |
| `start_timeout` | owned | max wait for the process to answer its health check (default 10m) |
| `health_path` | owned | path probed for readiness (defaults: kcpp `/api/admin/list_options`, llamacpp `/health`, openai `/v1/models`); any HTTP response counts |
| `idle_unload` | koboldcpp, llamacpp | unload the loaded model(s) after this idle time (frees VRAM, process stays up) |
| `idle_stop` | owned | kill the process after this idle time (for a command backend, this frees the GPU) |
| `extra_models` | all | models the backend serves that discovery can't report; always listed (even when a command backend isn't running), so they can be routed to / aliased. For koboldcpp, `template` is a `.kcpps` override for raw `.gguf` |

### Global `idle_unload`

The top-level `idle_unload` is a single knob that frees the GPU of *every* GPU backend after the same idle time, so you do not have to set `idle_unload` on each koboldcpp/llamacpp backend and `idle_stop` on each command backend separately. After the idle period elapses:

- a **koboldcpp** or **llamacpp** backend unloads its model(s) (VRAM freed, process stays up) — the same as its per-backend `idle_unload`;
- a **command** backend stops its process — the same as its per-backend `idle_stop` (for a command backend the process *is* the model, so stopping it frees the GPU).

It only fills in a per-backend timeout that is not set explicitly: a per-backend `idle_unload` (koboldcpp/llamacpp) or `idle_stop` (owned) always wins over the global for that backend. Remote backends (no `command`) are not GPU backends and are never affected.

### Model resolution

The `model` field of a request is resolved in this order:

1. `aliases` entry → `backend/model`
2. explicit `backend/model`
3. bare name, first backend (in config order) that lists it

A name is treated as `backend/model` only when the part before the first `/` is a known backend. This lets llama.cpp model names that contain `/` and `:` (e.g. `ggml-org/gemma-3-4b-it-GGUF:Q4_K_M`) be used as bare names — they are not misread as a `backend/model` target — while the explicit `llama/ggml-org/...` form still works.

### Model name rewriting

When a request's resolved model name is not one the backend reports it serves, the router rewrites it to a name the backend accepts — but only when the backend reports exactly one model. This is for a command backend started on demand that serves its model under a name you couldn't see before it was up: declare a placeholder via `extra_models` (or an alias) to route to it, and the router substitutes the real name once the backend is running. When the backend reports no models, or several it does not match, the name is sent as-is and the backend decides (the router never guesses among several).

### Routing the full OpenAI surface

The router proxies every OpenAI endpoint, not just completions. For each request it picks a backend, then forwards the method, path, query string and body unchanged (except the `model` field, which is rewritten to the backend's real name):

- **Model-bearing requests** (`chat/completions`, `completions`, `responses`, `embeddings`, `images`, `audio`, ...) — the `model` field selects the backend via the resolution order above, and is rewritten before forwarding.
- **`GET /v1/models`** — aggregated across all backends.
- **`GET /v1/models/{id}`** — resolved to the backend that lists `{id}`, then forwarded there.
- **Model-less requests** (`files`, `batches`, `vector_stores`, ...) — forwarded to the first backend in config order.

Endpoints a backend does not implement (e.g. `embeddings` on a text-only koboldcpp) pass through to the backend, which returns its own 404/405 — the router never fakes a response.

## How koboldcpp backends work

- **Attach mode** (no `command`): the router assumes your instance is already running (systemd, your script, ...). It reads the model list from `GET /api/admin/list_options` (falling back to `/v1/models`), checks the loaded model via `GET /api/v1/model` (the `result` field), and loads/unloads with `POST /api/admin/reload_config` — the same calls `kcpp-loader.ps1` makes.
- **Owned mode** (`command` set): the router spawns the process on startup, captures its output (tail via the admin API), restarts it when a request finds it dead, and kills the process tree on `idle_stop` or shutdown.
- **The router never loads or swaps models.** Koboldcpp loads the requested model itself when nothing is loaded, and does its own model routing otherwise. The router just forwards every request to the backend.
- The loaded model is reported by its GGUF name (e.g. `koboldcpp/MyModel-Q4_K_M`), which is not a `.kcppt` in `list_options`. The router adds it to the model list (prefix stripped) so the running model can be requested by the name koboldcpp actually reports.
- With nothing loaded, `/api/v1/model` answers 200 with the sentinel `inactive`. The router treats that as unloaded: no phantom model in the list, no unload requests against an already-unloaded backend.
- `idle_unload` issues `reload_config` with `unload_model` after the idle period, freeing VRAM while keeping the process warm. The next request is forwarded as usual; koboldcpp reloads the model itself.

### Passwords and the protected-model sentinel

If koboldcpp runs with `--password` (or `--adminpassword`), set `api_key` to that password. Without it:

- `/api/admin/list_options` answers **200 with an empty body** (not 401), so the router falls back to `/v1/models` for discovery
- `/api/v1/model` answers the sentinel `koboldcpp/protected-model`; the router treats that as "a model is loaded" (so it forwards, not reloads) and logs a warning once — fix `api_key` to get the real model name tracked and listed
- `reload_config` answers `{"success": false}`; the router's unload then polls `/api/v1/model` for up to 60s waiting for the model to actually unload, times out (it can't, without the admin key), and reports the failure

## How llama.cpp backends work

A `llamacpp` backend wraps one `llama-server` process. It works in both single-model mode and **router mode** (launched with no model, e.g. `llama-server --models-dir /models`), where one process manages many models, loading and unloading them on demand (LRU).

- **`base_url` is the server root** (e.g. `http://127.0.0.1:9931`), not the OpenAI root. The OpenAI API is served under `/v1` and the native API (`/models`, `/health`) under the root.
- **Discovery** uses the server's native `GET /models` endpoint, which in router mode lists *every* model with its `status` (`loaded`, `unloaded`, `loading`, `sleeping`, `downloading`, ...). An unloaded model is listed too, so it can be requested — the server loads it on demand. If the native endpoint is unavailable (single-model mode), discovery falls back to the OpenAI `GET /v1/models` endpoint (no per-model status).
- **The router never loads or swaps models.** It forwards every request to the server's `/v1` root and lets the server route by the `model` field (loading the model on demand). This is the same pure-proxy stance as koboldcpp.
- **Model management** is exposed through the admin API (see below): list models with status, load/unload a specific model, and reload the server's model list. These call the server's own `POST /models/load`, `POST /models/unload`, and `GET /models?reload=1`.
- **GPU**: a `llamacpp` backend is a GPU backend by locality. `idle_unload` unloads the loaded model(s) via the server's model API (frees VRAM, the process stays up and warm) — the same stance as koboldcpp; `idle_stop` (owned) stops the process to free everything. The server's own LRU also manages per-model VRAM.

## GPU arbitration

The local GPU is a single shared resource. A backend is a GPU backend by locality: **koboldcpp always, and any backend the router owns via `command`** (a local vLLM/Ollama/...). A remote backend (no `command`) does not touch the local GPU. The router keeps the GPU free so only one consumer is active at a time:

- **Before a model loads** — when a request is routed to a GPU backend, the router first releases every *other* active GPU backend (koboldcpp unloads its model; owned backends are killed) and any running job, then loads the model into the free GPU.
- **While a backend is loading** — a backend loading a model is unresponsive (its API is down mid-load), so its GPU can't be freed. A request routed to another backend first waits for any in-progress model load to finish (bounded by `swap_timeout`), then frees that backend's GPU. The wait covers the whole koboldcpp request (its API is single-threaded), the llama.cpp load, and an owned process's start. A client that leaves during the wait ends its request; a client that cancels mid-load keeps the load window open until the backend answers again, so other backends still wait for the load. A koboldcpp that is generating likewise can't be unloaded until it finishes; the router re-sends the unload until it is accepted, within a bounded wait.
- **Before a job runs** — a scheduled job starts only when no GPU backend is active (`GPUIdle`).
- **On idle** — `idle_unload` (koboldcpp) and `idle_stop` (owned) free the GPU automatically, which is what makes jobs eligible.

How a backend is freed:

| Backend | Active when | Freed by |
|---|---|---|
| koboldcpp (owned or attached) | a model is loaded | unload the model (admin API) |
| llamacpp (owned or attached) | a model is loaded | unload the model(s) (model API); `idle_stop` stops the process |
| openai, owned (vLLM, Ollama you spawn) | the process is running | stop the process tree |

An attached backend the router can't control (e.g. an Ollama you run yourself, no `command`) is not a GPU backend: the router neither counts it as busy nor tries to free it. To bring it under arbitration, own it — set `command` so the router spawns and can kill the process.

## Jobs (idle GPU tasks)

Run GPU-intensive commands (training, batch generation, ...) on a cron schedule, but only while the router's GPU is free. A job is eligible when **no GPU-using backend is active** (no loaded model, no running local process). Backends that don't use the local GPU — remote APIs, and attached backends the router can't see — never block a job.

```yaml
jobs:
  - name: nightly-train
    schedule: "0 2 * * *"      # standard 5-field cron (or @daily, @hourly, ...)
    command: "python train.py --epochs 1"
    workdir: /opt/train        # optional
    env: ["CUDA_VISIBLE_DEVICES=0"]   # optional
    timeout: 6h                # optional; kill the run after this long (0 = no limit)
    on_busy: defer             # optional; defer (default) or skip
    max_wait: 2h               # optional; with defer, give up after this (0 = wait forever)
```

How a scheduled run resolves:

- **GPU idle at the scheduled time** → the job starts.
- **GPU busy, `on_busy: defer`** → the job waits for the GPU to free, then starts. `max_wait` caps the wait (default `0` = wait until it's free); once the cap passes, the run is skipped.
- **GPU busy, `on_busy: skip`** → the run is dropped.

Notes:

- **A GPU backend must be freeable for a job to ever run** — `idle_unload` (koboldcpp) or `idle_stop` (owned), or a manual free, is what frees the VRAM. With neither set, the backend stays active and the job never becomes eligible.
- **LLM traffic preempts a running job.** When a request is routed to a GPU backend, any running job is killed so the model can load. A preempted job is not resumed; schedule it to tolerate that.
- One instance per job at a time (no overlapping runs). A job missed while the router was down is not caught up — it runs at its next scheduled time.
- Jobs are stopped on router shutdown.
- `POST /admin/jobs/{name}/run` starts a job immediately, bypassing the idle check (the operator's explicit call).

### Job options

| Option | Required | Meaning |
|---|---|---|
| `name` | yes | unique job name |
| `schedule` | yes | cron expression (5 fields) or a descriptor like `@daily` |
| `command` | yes | command line to run (split on spaces, quotes honored) |
| `workdir` | no | working directory |
| `env` | no | extra `KEY=VALUE` env vars |
| `timeout` | no | max run time; the run is killed after this (0 = no limit) |
| `on_busy` | no | `defer` (default) or `skip` — behavior when the GPU is busy at the scheduled time |
| `max_wait` | no | with `defer`, how long to wait for the GPU before skipping (0 = wait forever) |

## Down detection and recovery

The router notices when a backend goes down and keeps checking it, so a backend that comes back is picked up automatically:

- **Marked down as it happens.** A failed request (connection refused, reset, timeout) marks the backend `unhealthy` — unless the client canceled the request, which is the client leaving, not the backend failing. An owned process that dies on its own marks the backend `stopped` immediately, without waiting for the next discovery.
- **Re-checked every `health_interval`** (default 15s). A backend marked `unhealthy` is re-discovered on that cadence until it answers again; the router logs `backend is up again` and routes to it as usual. Healthy backends are not probed on this cadence — that is `refresh_interval`'s job.
- **The health loop never starts processes.** A backend stopped on purpose (never started, or stopped by `idle_stop` / the admin API) stays `stopped` and comes back on the next request (`EnsureLoaded`) or via the admin API — exactly like before. A timer-driven auto-restart would fight GPU arbitration and crash-loop broken commands.
- **A dead process does not hold the GPU.** `GPUActive` keys off liveness, not the PID record: a dead owned process stops blocking jobs and other backends' model loads right away.

## Admin API

| Endpoint | Action |
|---|---|
| `GET /admin/backends` | all backends: state, loaded model, models, pid, owned |
| `GET /admin/backends/{name}/logs?lines=100` | tail captured process output |
| `POST /admin/backends/{name}/start` | start the managed process |
| `POST /admin/backends/{name}/stop` | kill the managed process |
| `POST /admin/backends/{name}/unload` | free the GPU: unload the model (koboldcpp/llamacpp) or stop an owned process |
| `POST /admin/backends/{name}/discover` | re-discover models now |
| `POST /admin/load` | shared: load a model or start a command backend (body `{"model": ...}` or `{"backend": ...}`) |
| `POST /admin/unload` | shared: unload a model or stop a command backend (body `{"model": ...}`, `{"backend": ...}`, or `{"all": true}` to free every GPU backend) |
| `GET /admin/backends/{name}/models` | llama.cpp: list models with per-model status |
| `POST /admin/backends/{name}/models/load` | llama.cpp: load a model (body `{"model": ...}`) |
| `POST /admin/backends/{name}/models/unload` | llama.cpp: unload a model (body `{"model": ...}`) |
| `POST /admin/backends/{name}/models/reload` | llama.cpp: refresh the server's model list |
| `GET /admin/jobs` | all jobs: schedule, next/last run, last exit, running |
| `GET /admin/jobs/{name}` | one job |
| `GET /admin/jobs/{name}/logs?lines=100` | tail captured job output |
| `POST /admin/jobs/{name}/run` | start the job now (bypasses the idle check) |

Backend states: `stopped`, `starting`, `ready`, `swapping`, `unloaded`, `unhealthy`.

### Shared model load / unload

`POST /admin/load` and `POST /admin/unload` are one uniform API across every backend type. The target is given in the JSON body:

- `{"model": "..."}` — resolved like request routing (alias → `backend/model` → bare name).
- `{"backend": "..."}` — the whole backend, without a specific model.
- `{"all": true}` — unload only: free every GPU backend in one call. It cannot be combined with `model`/`backend`, and `POST /admin/load` rejects it.

What each backend type does:

| Backend | `load` | `unload` |
|---|---|---|
| koboldcpp | loads the model via its admin API (`reload_config`; an `extra_models` `template` is passed as `overrideconfig`) | unloads the loaded model (process stays up) |
| llamacpp | the server's `POST /models/load` loads the model | the server's model API unloads the model — or every loaded model when no `model` is given (process stays up) |
| command (owned) | starts the process | **stops the process** — for a command backend the process is the model, so stopping it is what frees the GPU |
| remote (attached openai) | 400 — nothing local to load | 400 — nothing local to unload |

A command backend that is not running is started automatically on `load`. Loading a GPU backend frees the GPU first, exactly like the request path: every other active GPU backend is released (koboldcpp unloads its model, an owned process is stopped) and any running job is preempted, so the model loads into a free GPU. `load` returns once the backend accepted the request; koboldcpp loads asynchronously, so poll `GET /admin/backends` (or `/v1/models`) until the model shows up. Unloading a backend with nothing loaded is a no-op success. These are operator actions on the control plane — the `/v1` request path is unchanged: it never issues loads, it lets each backend route.

Global unload (`POST /admin/unload` with `{"all": true}`) frees every GPU backend at once — koboldcpp and llamacpp unload their models (processes stay up), owned command backends stop their processes, remote backends are skipped — and reports each backend's outcome (`{"backends": [{"backend": ..., "status": ...}]}`). It is best-effort: one backend failing does not stop the others. Jobs are not touched; they only run while the GPU is idle.

## systemd (Linux)

```ini
[Unit]
Description=llm-router
After=network.target

[Service]
ExecStart=/opt/llm-router/llm-router -config /opt/llm-router/config.yaml
Environment=ROUTER_API_KEY=...
Environment=KCPP_API_KEY=...
Environment=OPENAI_API_KEY=...
Restart=on-failure
User=llm

[Install]
WantedBy=multi-user.target
```

## Notes / limitations

- The router never loads or swaps models **on the request path**: it forwards every request and lets the backend load/route. To load or unload a model explicitly, use the shared admin API (`POST /admin/load` / `POST /admin/unload`), which drives each backend's own model management — or starts/stops a command backend's process.
- The health check counts *any* HTTP response as "up"; a backend that answers but can't serve a specific model will surface that on the first request.

## License

Mozilla Public License 2.0 (MPL-2.0). See [LICENSE](LICENSE). Each source file carries the MPL-2.0 notice; the full license text is in the `LICENSE` file.
