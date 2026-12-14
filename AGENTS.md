# AGENTS.md

Guidance for AI agents working in this repository.

`llm-router` is a small OpenAI-compatible LLM router in Go. It sits in front of one or more engines (koboldcpp, vLLM, llama.cpp server, LM Studio, remote OpenAI APIs) and forwards every request to the right one based on the `model` field. Single `main` package; the only external dependency is `gopkg.in/yaml.v3`.

## The one rule: the request path is a pure proxy

The router **never loads or swaps models while forwarding**. Koboldcpp loads the requested model itself (when nothing is loaded) and does its own model routing; a llama.cpp server routes by the `model` field and loads on demand. `EnsureLoaded` only starts the managed process (when owned) and then forwards — it does not load, swap, or poll. If a change tempts you to make the router "manage" models on the request path, stop: that is the backend's job.

The **admin API is the operator's control plane** and may drive the backends' own model management: `POST /admin/load` / `POST /admin/unload` (shared; target given as `{"model": ...}` — resolved like request routing — `{"backend": ...}`, or, unload-only, `{"all": true}` to free every GPU backend in one call) and the per-backend endpoints issue the backend's own calls: koboldcpp's `reload_config`, llama.cpp's `/models/load|unload`, or start/stop of a command backend's process. The router relays; the backend does the work. Unloading a command backend means stopping its process — for it, the process is the model. A remote backend (no `command`) has nothing local to load or unload and gets a 400.

## How routing works

- **Resolution order** for the `model` field: an `aliases` entry → an explicit `backend/model` → a bare name (the first backend in config order that lists it).
- **Model name rewriting**: when the resolved model name is not one the backend reports it serves (`ServedModels`, discovery only — not `extra_models`), the proxy rewrites it to the single served model, but only when there is exactly one. Zero or several served models → sent as-is. This is what lets a command backend be routed to before its real model name is known.
- **Transparent pass-through**: `HandleV1` routes *any* path under `/v1` (or at the root, no prefix) to a backend. Method, path, query, and headers are preserved; the backend returns its own 404/405 for endpoints it does not implement. The router never fakes a response.
- **`GET /v1/models`** is aggregated across all backends; **`GET /v1/models/{id}`** resolves to the backend that lists `{id}`. Model-less requests go to the first backend in config order.
- **`Forward` takes the HTTP method** so body-less requests (GET, DELETE) work, not just POST.

## GPU arbitration and idle jobs

The local GPU is a shared resource. A backend is a GPU backend by locality (`BackendConfig.UsesGPU`: `Type == "koboldcpp" || Command != ""`) — koboldcpp always, and any backend the router owns via `command`. A remote backend (no `command`) does not touch the local GPU. The router keeps the GPU free so only one consumer is active at a time:

- **`Router.GPUIdle`** = no GPU backend is `GPUActive`. A backend is active when it holds VRAM: koboldcpp with a loaded model, an owned openai with a running process.
- **Before a model loads**, the proxy and `POST /admin/load` release every other active GPU backend (`Router.freeOtherGPU`) and any running job, so the model loads into a free GPU. `FreeGPU` is per-type: koboldcpp unloads, owned openai stops the process.
- **A backend loading a model is unresponsive** (its API is down mid-load), so it cannot be freed then: a request to another backend first waits for in-progress model loads (`Router.waitOtherLoads`, bounded by `swap_timeout` — repurposed for this; it was legacy/unused). A load window is open from the moment a forward that will make the backend load starts until it returns (`Router.beginLoad` / `willLoad`): the whole koboldcpp request (single-threaded API), the llama.cpp load, an owned process's start. Cancellation: a client that leaves during the wait ends its request (nothing freed, nothing served); a client that cancels mid-load hands the window to `Router.trackLoadUntilResponsive`, which keeps it open until the backend answers again (bounded by `swap_timeout`), so other backends still wait for the load instead of contending. `LlamaCPP.FreeGPU` additionally refreshes the server's model status before unloading (the tracked status can be minutes stale) and leaves loading models alone until the load settles — unloading mid-load makes the server force-kill it. `KoboldCPP.FreeGPU` re-sends the unload on each poll: koboldcpp's single-threaded API does not read it while generating.
- **Idle timeouts** (`lifecycle.go`): `idle_unload` is koboldcpp-only (unloads the model, keeps the process); `idle_stop` kills an owned process — for a command backend that is how the GPU is freed. `idle_unload` is rejected at config load for non-kobold backends.
- **`jobs:`** run GPU-intensive commands on a cron schedule, only while `GPUIdle`. The scheduler (`jobs.go`) ticks every 15s; `on_busy` is `defer` (bounded by `max_wait`) or `skip`. Jobs are the one non-backend process the router spawns — they reuse `splitCommand`, `procGroupAttr`, `logBuffer` from `process.go`.

- **Jobs need the GPU to be freeable to ever run** — `idle_unload`/`idle_stop` (or a manual free) is what frees the VRAM.
- **A preempted job is not resumed**: LLM traffic (and any GPU model load) kills a running job first.

## Down detection and recovery

A backend that goes down is noticed as it happens and re-checked until it returns (`healthLoop`, `lifecycle.go`; cadence `health_interval`, default 15s):

- **A failed `Forward` marks the backend `StateUnhealthy`** — unless `ctx.Err() != nil`: a canceled request is the client leaving, not the backend failing.
- **An owned process that dies on its own marks the backend `StateStopped` immediately**, via the `ProcessManager.OnExit` hook (`process.go`). The hook fires only when `p.cmd == cmd` in the wait goroutine: a deliberate `Stop` clears `cmd` first, and a newer `Start` replaces it, so neither counts as an unexpected death.
- **The health loop re-discovers only `StateUnhealthy` backends** and logs only the recovery transition. It never starts processes: `StateStopped` means stopped by design (never started, idle-stopped, or dead) and comes back on the next request (`EnsureLoaded`) or via the admin API — a timer-driven auto-restart would fight GPU arbitration and crash-loop broken commands.
- **`GPUActive` keys off liveness, not the PID record** (`pm.Alive()`, not `PID() != 0`): a dead process keeps its PID until `Stop` and must not count as holding VRAM, or it blocks jobs and other backends' loads forever.

## Gotchas (reasons behind non-obvious code)

- **The loaded-model prefix is stripped.** Koboldcpp reports the loaded model by its GGUF name; the router adds it to the model list with the `koboldcpp/` prefix *removed*, because that prefix would collide with the `backend/model` syntax.
- **Config env expansion is `os.Expand(string(data), os.Getenv)`.** The mapping func receives the variable name *without* braces; a custom mapping that checks for `{` breaks expansion (this was a real 401 bug). Secrets belong in env vars, not inline — a literal `$` in the config file is treated as a variable reference and gets mangled.
- **Retry-once on transient connection errors.** `forwardWithRetry` re-sends once on stale keep-alive failures (`server closed idle connection`, `broken pipe`, `connection reset by peer`, `EOF`). This is safe only because a non-nil `Forward` error means no response was received and the body is already in memory. Non-connection errors are not retried.
- **Backend auth headers are set *after* client headers are copied**, so a client cannot spoof the backend's `Authorization`. Key comparison is constant-time (`crypto/subtle`).
- **Process ownership is gated on `command`.** `command` set = owned (the router spawns, restarts, and kills the process tree); omitted = attach to an existing instance.

## Build, test, deploy

```sh
go vet ./...
go test -count=1 ./...
go build -o llm-router.exe .                          # native (Windows dev)
GOOS=linux GOARCH=amd64 go build -o llm-router-linux .  # production target
```

Production runs on **Linux** (Docker); development happens on **Windows**, so the Linux `amd64` binary is the deployable. Production topology: client → Caddy (TLS) → router (`0.0.0.0:5002`) → local koboldcpp (`127.0.0.1:5001`).

## Conventions

- **Comments are purposeful.** A comment explains what the code cannot show on its own — the why, the gotcha, the non-obvious constraint. It does not narrate the change ("fixed the 401 bug", "changed X to Y"); that belongs in the commit message. If a comment only restates what the code already says, leave it out.
- **Don't hard-wrap Markdown prose.** In all Markdown files, write paragraphs and list items as single natural lines and let the renderer wrap them. Don't manually wrap at a fixed column — it creates noisy diffs.
- **New `.go` files need the MPL-2.0 header** — copy the top of any existing file. The project is licensed MPL-2.0 (see `LICENSE`).
- **`test-live.yaml` is gitignored and points at a live server** (uses `${KCPP_API_KEY}`). It is for manual testing only; keep it out of commits and be aware requests through it hit a real endpoint.
- **Config schema lives in `config.example.yaml` and `README.md`** — update both when you add a config field. The full endpoint-routing and koboldcpp-admin-API behavior is documented in `README.md`.
- **CI** (`.github/workflows/ci.yml`) runs vet + build + test on push/PR. **Release** (`.github/workflows/release.yml`) builds cross-platform binaries and publishes a GitHub Release on a `v*` tag. In the release build, `-trimpath` is a `go build` flag — keep it on the build line, not in `-ldflags`.
