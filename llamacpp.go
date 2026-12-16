// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"sync"
	"time"
)

// LlamaCPP is a backend for one llama.cpp server (llama-server). It works in
// both single-model mode and router mode (one process managing many models,
// loading and unloading them on demand). The server is OpenAI-compatible, so
// requests are forwarded to its /v1 root; discovery uses the server's native
// GET /models endpoint (which lists every model with its status in router
// mode), falling back to the OpenAI GET /v1/models endpoint.
//
// The server manages its own models (load/unload, LRU). The router never loads
// or swaps models — it forwards every request and lets the server route. When
// cfg.Command is set the router owns the process (spawn/restart/kill);
// otherwise it attaches to an already-running instance.
//
// base_url is the server root (e.g. http://127.0.0.1:9931), not the OpenAI
// root: the OpenAI API is served under /v1 and the native API (/models,
// /health) under the root.
type LlamaCPP struct {
	cfg BackendConfig
	pm  *ProcessManager

	controlClient *http.Client // short timeout, control plane (discovery, model actions)
	proxyClient   *http.Client // no timeout, data plane (Forward)

	stateMu sync.RWMutex
	state   State
	models  []Model
	served  []string          // names the backend reports (discovery only)
	status  map[string]string // per-model status (loaded, unloaded, loading, ...)

	actMu   sync.Mutex
	lastAct time.Time
}

func NewLlamaCPP(cfg BackendConfig) *LlamaCPP {
	l := &LlamaCPP{
		cfg:           cfg,
		controlClient: &http.Client{Timeout: 30 * time.Second},
		proxyClient:   &http.Client{},
		state:         StateStopped,
		lastAct:       time.Now(),
		models:        cfg.ExtraModelList(),
		status:        map[string]string{},
	}
	if cfg.Command != "" {
		l.pm = NewProcessManager(cfg.Name, cfg.Command, cfg.WorkDir, cfg.Env,
			cfg.BaseURL+cfg.HealthPath, cfg.StartTimeout)
		l.pm.OnExit(func() { l.setState(StateStopped) })
	}
	return l
}

func (l *LlamaCPP) Name() string { return l.cfg.Name }
func (l *LlamaCPP) Type() string { return "llamacpp" }
func (l *LlamaCPP) Touch()       { l.actMu.Lock(); l.lastAct = time.Now(); l.actMu.Unlock() }
func (l *LlamaCPP) LastActivity() time.Time {
	l.actMu.Lock()
	defer l.actMu.Unlock()
	return l.lastAct
}

func (l *LlamaCPP) setState(s State) {
	l.stateMu.Lock()
	l.state = s
	l.stateMu.Unlock()
}

func (l *LlamaCPP) State() State {
	l.stateMu.RLock()
	defer l.stateMu.RUnlock()
	return l.state
}

// LoadedModel is always empty: a llama.cpp server (router mode) has no single
// loaded model. Per-model state is exposed via ModelStatuses.
func (l *LlamaCPP) LoadedModel() string { return "" }

func (l *LlamaCPP) Models() []Model {
	l.stateMu.RLock()
	defer l.stateMu.RUnlock()
	out := make([]Model, len(l.models))
	copy(out, l.models)
	return out
}

func (l *LlamaCPP) ServedModels() []string {
	l.stateMu.RLock()
	defer l.stateMu.RUnlock()
	out := make([]string, len(l.served))
	copy(out, l.served)
	return out
}

// ModelStatuses returns a copy of the per-model status map (model name ->
// status such as "loaded", "unloaded", "loading", "sleeping", "downloading").
// It is empty for a server that does not report status (single-model mode).
func (l *LlamaCPP) ModelStatuses() map[string]string {
	l.stateMu.RLock()
	defer l.stateMu.RUnlock()
	out := make(map[string]string, len(l.status))
	for k, v := range l.status {
		out[k] = v
	}
	return out
}

func (l *LlamaCPP) PID() int {
	if l.pm == nil {
		return 0
	}
	return l.pm.PID()
}

func (l *LlamaCPP) Logs(lines int) string {
	if l.pm == nil {
		return ""
	}
	return l.pm.Logs(lines)
}

func (l *LlamaCPP) StartProcess(ctx context.Context) error {
	if l.pm == nil {
		return ErrNoProcess
	}
	return l.pm.Start(ctx)
}

func (l *LlamaCPP) StopProcess() {
	if l.pm == nil {
		return
	}
	l.pm.Stop()
	l.setState(StateStopped)
}

// do sends a control-plane request to the server root and returns the
// response. body is JSON-encoded when non-nil.
func (l *LlamaCPP) do(ctx context.Context, method, path string, body any) (*http.Response, error) {
	var rdr io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return nil, err
		}
		rdr = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, l.cfg.BaseURL+path, rdr)
	if err != nil {
		return nil, err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if l.cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+l.cfg.APIKey)
	}
	return l.controlClient.Do(req)
}

// Discover refreshes the model list and per-model status. It prefers the
// server's native GET /models endpoint (router mode: every model with its
// status), falling back to the OpenAI GET /v1/models endpoint (single-model
// mode, or a server without the native endpoint).
func (l *LlamaCPP) Discover(ctx context.Context) error {
	// extra_models are always listed (even when the process is down), so a
	// command backend can be routed to / aliased before it starts.
	extra := l.cfg.ExtraModelList()
	if l.pm != nil && !l.pm.Alive() {
		l.stateMu.Lock()
		l.models = extra
		l.served = nil
		l.status = map[string]string{}
		l.state = StateStopped
		l.stateMu.Unlock()
		return nil
	}
	models, served, status, err := l.fetchModels(ctx)
	if err != nil {
		l.setState(StateUnhealthy)
		return err
	}
	models = appendModelsUnique(models, extra)
	l.stateMu.Lock()
	l.models = models
	l.served = served
	l.status = status
	l.state = StateReady
	l.stateMu.Unlock()
	return nil
}

// fetchModels returns the model list, the served names, and the per-model
// status. It tries the native GET /models endpoint first (rich, with status);
// a 200 there is authoritative even when the list is empty, so only a non-200
// or a connection error falls through to the OpenAI GET /v1/models endpoint.
func (l *LlamaCPP) fetchModels(ctx context.Context) ([]Model, []string, map[string]string, error) {
	if resp, err := l.do(ctx, http.MethodGet, "/models", nil); err == nil {
		defer resp.Body.Close()
		if resp.StatusCode == http.StatusOK {
			var out struct {
				Data []struct {
					ID     string `json:"id"`
					Status struct {
						Value string `json:"value"`
					} `json:"status"`
				} `json:"data"`
			}
			if err := json.NewDecoder(resp.Body).Decode(&out); err == nil {
				models := make([]Model, 0, len(out.Data))
				served := make([]string, 0, len(out.Data))
				status := make(map[string]string, len(out.Data))
				for _, m := range out.Data {
					models = append(models, Model{Name: m.ID, Backend: l.cfg.Name})
					served = append(served, m.ID)
					if m.Status.Value != "" {
						status[m.ID] = m.Status.Value
					}
				}
				return models, served, status, nil
			}
		}
	}
	resp, err := l.do(ctx, http.MethodGet, "/v1/models", nil)
	if err != nil {
		return nil, nil, nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, nil, nil, fmt.Errorf("GET /v1/models: status %d", resp.StatusCode)
	}
	var out struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, nil, nil, fmt.Errorf("decoding models: %w", err)
	}
	models := make([]Model, 0, len(out.Data))
	served := make([]string, 0, len(out.Data))
	for _, m := range out.Data {
		models = append(models, Model{Name: m.ID, Backend: l.cfg.Name})
		served = append(served, m.ID)
	}
	return models, served, map[string]string{}, nil
}

// EnsureLoaded starts the managed process if needed. The server serves
// whatever models it has (loading them on demand); there is nothing to swap.
func (l *LlamaCPP) EnsureLoaded(ctx context.Context, model string) error {
	if l.pm != nil && !l.pm.Alive() {
		l.setState(StateStarting)
		if err := l.pm.Start(ctx); err != nil {
			l.setState(StateUnhealthy)
			return fmt.Errorf("starting backend: %w", err)
		}
	}
	l.setState(StateReady)
	return nil
}

// GPUActive reports whether the backend is consuming the local GPU's VRAM. A
// dead owned process is not active (Alive, not "has a PID": a dead process
// keeps its PID record until Stop). With per-model status (router mode) it
// is active when a model is loaded or loading; without status (single-model
// mode) the server's model is loaded whenever it is up, so a ready state
// counts as active.
func (l *LlamaCPP) GPUActive() bool {
	if l.pm != nil && !l.pm.Alive() {
		return false
	}
	l.stateMu.RLock()
	defer l.stateMu.RUnlock()
	if len(l.status) > 0 {
		for _, s := range l.status {
			if s == "loaded" || s == "loading" {
				return true
			}
		}
		return false
	}
	return l.state == StateReady
}

// FreeGPU unloads every loaded model via the server's model API (frees VRAM,
// the process stays up and warm). It works for owned and attached backends
// alike (the model API is reachable in both) and is a no-op when nothing is
// loaded (e.g. single-model mode, which has no per-model status).
//
// The tracked status can be stale — the server manages its own models (LRU
// eviction, on-demand loads) and discovery is periodic — so FreeGPU refreshes
// before acting and re-checks after. Unloading a model that is still loading
// makes the server force-kill the in-flight load (400 "model is not running"),
// so loading models are left alone until the load settles; loaded models are
// unloaded, and a refused unload (stale status) is retried, up to a deadline.
// Unloads are synchronous (wait=1) and re-checks are paced, so a model that
// is still stopping is not re-unloaded in a tight loop.
func (l *LlamaCPP) FreeGPU(ctx context.Context) error {
	deadline := time.Now().Add(60 * time.Second)
	for {
		discErr := l.Discover(ctx)
		still := 0
		for name, status := range l.ModelStatuses() {
			if status != "loaded" && status != "loading" {
				continue
			}
			still++
			if status == "loading" {
				// The server force-kills a model that is still loading when
				// it is unloaded (400 "model is not running"), killing the
				// in-flight load with it. Wait for the load to settle and
				// unload once it is loaded.
				continue
			}
			if err := l.UnloadModel(ctx, name); err != nil {
				log.Printf("[%s] unload %q: %v", l.cfg.Name, name, err)
			}
		}
		if still == 0 {
			return nil
		}
		if discErr != nil {
			// The server is unreachable: what it reports is out of reach, and
			// the health loop will re-check it.
			return discErr
		}
		if !time.Now().Before(deadline) {
			return fmt.Errorf("timed out freeing GPU: %d model(s) still loaded", still)
		}
		// Pace every re-check: a successful unload is asynchronous on the
		// server (the model keeps reporting "loaded" until its process exits),
		// so re-discovering immediately would hammer the server with unload
		// requests while the model is still stopping.
		time.Sleep(2 * time.Second)
	}
}

func (l *LlamaCPP) Forward(ctx context.Context, method, subpath string, body []byte, headers http.Header) (*http.Response, error) {
	if l.pm != nil && !l.pm.Alive() {
		l.setState(StateStopped)
		return nil, fmt.Errorf("backend process is not running")
	}
	var rdr io.Reader
	if body != nil {
		rdr = bytes.NewReader(body)
	}
	req, err := http.NewRequestWithContext(ctx, method, l.cfg.BaseURL+"/v1"+subpath, rdr)
	if err != nil {
		return nil, err
	}
	copyRequestHeaders(req, headers)
	if l.cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+l.cfg.APIKey)
	}
	resp, err := l.proxyClient.Do(req)
	if err != nil {
		// Unreachable: mark the backend down so the health loop re-checks it.
		// A canceled context is the client leaving, not the backend failing.
		if ctx.Err() == nil {
			l.setState(StateUnhealthy)
		}
		return nil, err
	}
	return resp, nil
}

// LoadModel asks the server to load a model (router mode). It is a no-op if
// the model is already loaded.
func (l *LlamaCPP) LoadModel(ctx context.Context, model string) error {
	return l.modelAction(ctx, "/models/load", model)
}

// UnloadModel asks the server to unload a model (router mode), freeing its
// VRAM. wait=1 makes the server block until the model is actually gone:
// without it the unload is asynchronous and the model keeps reporting
// "loaded" until its process exits.
func (l *LlamaCPP) UnloadModel(ctx context.Context, model string) error {
	return l.modelAction(ctx, "/models/unload?wait=1", model)
}

// ReloadModels refreshes the server's model list from its source (router
// mode): models removed from the source are unloaded, new ones are added.
func (l *LlamaCPP) ReloadModels(ctx context.Context) error {
	resp, err := l.do(ctx, http.MethodGet, "/models?reload=1", nil)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("reload models: status %d", resp.StatusCode)
	}
	return l.Discover(ctx)
}

// modelAction sends a load/unload request to the server's model API and
// reports a non-200 as an error carrying the server's response body.
func (l *LlamaCPP) modelAction(ctx context.Context, path, model string) error {
	resp, err := l.do(ctx, http.MethodPost, path, map[string]string{"model": model})
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		data, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return fmt.Errorf("%s %q: status %d: %s", path, model, resp.StatusCode, strings.TrimSpace(string(data)))
	}
	return nil
}
