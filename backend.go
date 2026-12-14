// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

package main

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"time"
)

type State int

const (
	StateStopped State = iota
	StateStarting
	StateReady
	StateSwapping
	StateUnloaded
	StateUnhealthy
)

func (s State) String() string {
	switch s {
	case StateStopped:
		return "stopped"
	case StateStarting:
		return "starting"
	case StateReady:
		return "ready"
	case StateSwapping:
		return "swapping"
	case StateUnloaded:
		return "unloaded"
	case StateUnhealthy:
		return "unhealthy"
	}
	return "unknown"
}

type Model struct {
	Name    string `json:"name"`
	Backend string `json:"backend"`
}

var ErrNoProcess = fmt.Errorf("backend has no managed process")

// Backend is one upstream engine (koboldcpp instance, OpenAI-compatible
// server, remote API).
type Backend interface {
	Name() string
	Type() string
	State() State
	LoadedModel() string
	Models() []Model
	// ServedModels returns the model names the backend reports it serves
	// (discovery only, excluding declared extra_models); empty while the
	// backend is not running. The proxy uses it to rewrite a requested model
	// to a name the backend actually accepts.
	ServedModels() []string
	// PID of the managed process, 0 when the router does not own one.
	PID() int
	Logs(lines int) string

	// Discover refreshes the model list and current state.
	Discover(ctx context.Context) error
	// EnsureLoaded makes the backend able to serve a request: a no-op when a
	// model is already loaded (the backend does its own model routing), a
	// load of `model` when nothing is loaded, or a process start. It does
	// not swap models. Serializes internally.
	EnsureLoaded(ctx context.Context, model string) error
	// GPUActive reports whether the backend is currently consuming the local
	// GPU's VRAM (a loaded model, or a running local process).
	GPUActive() bool
	// FreeGPU releases the backend's local GPU: unloads the model (koboldcpp)
	// or stops the owned process. It is a no-op for a backend the router
	// cannot free (an attached, non-owned backend).
	FreeGPU(ctx context.Context) error
	// Forward sends an OpenAI request to the backend. method is the HTTP
	// method (POST, GET, ...); subpath is relative to the backend's OpenAI
	// root and may carry a query string, e.g. "/chat/completions?stream=true".
	// body is nil for requests without a body.
	Forward(ctx context.Context, method, subpath string, body []byte, headers http.Header) (*http.Response, error)

	StartProcess(ctx context.Context) error
	StopProcess()

	Touch()
	LastActivity() time.Time
}

// Router is the model registry and resolver.
type Router struct {
	cfg      *Config
	backends map[string]Backend
	cfgs     map[string]BackendConfig
	order    []string
	jobs     *jobRunner

	// loadMu guards loading: the open model-load window of each backend
	// (closed when its loading forward returns). Requests to other backends
	// wait for these windows so they do not contend with a load in progress.
	loadMu  sync.Mutex
	loading map[string]chan struct{}
}

func NewRouter(cfg *Config) *Router {
	r := &Router{
		cfg:      cfg,
		backends: map[string]Backend{},
		cfgs:     map[string]BackendConfig{},
		loading:  map[string]chan struct{}{},
	}
	for _, bc := range cfg.Backends {
		var b Backend
		switch bc.Type {
		case "koboldcpp":
			b = NewKoboldCPP(bc, cfg.SwapTimeout)
		case "openai":
			b = NewOpenAIBackend(bc)
		case "llamacpp":
			b = NewLlamaCPP(bc)
		}
		r.backends[bc.Name] = b
		r.cfgs[bc.Name] = bc
		r.order = append(r.order, bc.Name)
	}
	r.jobs = newJobRunner(r)
	return r
}

// Resolve maps a client model name to (backend, real model name).
// Accepts: alias, "backend/model", or a bare name found on any backend. A bare
// name may itself contain "/" (llama.cpp names like "ggml-org/...:Q4_K_M"); it
// is only treated as a "backend/model" target when the part before the first
// "/" is a known backend.
func (r *Router) Resolve(model string) (Backend, string, error) {
	if model == "" {
		return nil, "", fmt.Errorf("model is required")
	}
	if target, ok := r.cfg.Aliases[model]; ok {
		return r.resolveTarget(target)
	}
	if strings.Contains(model, "/") {
		// "backend/model" only when the prefix is a known backend; otherwise
		// fall through to the bare-name search below.
		if prefix, _, ok := strings.Cut(model, "/"); ok && r.backends[prefix] != nil {
			return r.resolveTarget(model)
		}
	}
	for _, name := range r.order {
		for _, m := range r.backends[name].Models() {
			if m.Name == model {
				return r.backends[name], model, nil
			}
		}
	}
	return nil, "", fmt.Errorf("model %q not found on any backend", model)
}

func (r *Router) resolveTarget(target string) (Backend, string, error) {
	parts := strings.SplitN(target, "/", 2)
	if len(parts) != 2 || parts[0] == "" || parts[1] == "" {
		return nil, "", fmt.Errorf("invalid model target %q (want backend/model)", target)
	}
	b, ok := r.backends[parts[0]]
	if !ok {
		return nil, "", fmt.Errorf("unknown backend %q", parts[0])
	}
	return b, parts[1], nil
}

// appendModelsUnique appends m to list, skipping any name already present.
func appendModelsUnique(list, m []Model) []Model {
	seen := make(map[string]bool, len(list))
	for _, x := range list {
		seen[x.Name] = true
	}
	for _, x := range m {
		if !seen[x.Name] {
			list = append(list, x)
			seen[x.Name] = true
		}
	}
	return list
}
