// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// HandleAdmin serves the management API:
//
//	GET  /admin/backends                    list backends with state
//	GET  /admin/backends/{name}/logs        tail captured process logs
//	POST /admin/backends/{name}/start       start the managed process
//	POST /admin/backends/{name}/stop        kill the managed process
//	POST /admin/backends/{name}/unload      free the GPU (unload model / stop owned process)
//	POST /admin/backends/{name}/discover    re-discover models now
//	POST /admin/load                        load a model / start a command backend (body {"model"} or {"backend"})
//	POST /admin/unload                      unload a model / stop a command backend (body {"model"}, {"backend"}, or {"all": true})
func (r *Router) HandleAdmin(w http.ResponseWriter, req *http.Request) {
	if !r.authOK(req) {
		writeJSON(w, http.StatusUnauthorized, map[string]any{"error": "invalid or missing API key"})
		return
	}
	parts := strings.Split(strings.Trim(strings.TrimPrefix(req.URL.Path, "/admin"), "/"), "/")
	switch parts[0] {
	case "backends":
		r.handleAdminBackends(w, req, parts)
	case "jobs":
		r.handleAdminJobs(w, req, parts)
	case "load", "unload":
		if len(parts) > 1 {
			http.Error(w, "not found", http.StatusNotFound)
			return
		}
		if parts[0] == "load" {
			r.handleAdminLoad(w, req)
		} else {
			r.handleAdminUnload(w, req)
		}
	default:
		http.Error(w, "not found", http.StatusNotFound)
	}
}

func (r *Router) handleAdminBackends(w http.ResponseWriter, req *http.Request, parts []string) {
	if len(parts) == 1 {
		if req.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		r.handleAdminList(w)
		return
	}
	name := parts[1]
	b, ok := r.backends[name]
	if !ok {
		writeJSON(w, http.StatusNotFound, map[string]any{"error": "unknown backend " + name})
		return
	}
	action := ""
	if len(parts) > 2 {
		action = parts[2]
	}

	// The models sub-resource (llama.cpp model management) is handled
	// separately: it has its own sub-actions (load/unload/reload).
	if action == "models" {
		r.handleAdminModels(w, req, b, parts)
		return
	}

	switch {
	case req.Method == http.MethodGet && action == "":
		r.handleAdminList(w)

	case req.Method == http.MethodGet && action == "logs":
		lines := 100
		if v := req.URL.Query().Get("lines"); v != "" {
			if n, err := strconv.Atoi(v); err == nil && n > 0 {
				lines = n
			}
		}
		writeJSON(w, http.StatusOK, map[string]any{"backend": name, "logs": b.Logs(lines)})

	case req.Method == http.MethodPost && action == "start":
		if err := b.StartProcess(req.Context()); err != nil {
			writeJSON(w, http.StatusBadGateway, map[string]any{"error": err.Error()})
			return
		}
		b.Discover(req.Context())
		writeJSON(w, http.StatusOK, map[string]any{"backend": name, "state": b.State().String()})

	case req.Method == http.MethodPost && action == "stop":
		b.StopProcess()
		writeJSON(w, http.StatusOK, map[string]any{"backend": name, "state": b.State().String()})

	case req.Method == http.MethodPost && action == "unload":
		if err := b.FreeGPU(req.Context()); err != nil {
			writeJSON(w, http.StatusBadGateway, map[string]any{"error": err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"backend": name, "state": b.State().String()})

	case req.Method == http.MethodPost && action == "discover":
		if err := b.Discover(req.Context()); err != nil {
			writeJSON(w, http.StatusBadGateway, map[string]any{"error": err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"backend": name, "models": b.Models()})

	default:
		http.Error(w, "not found", http.StatusNotFound)
	}
}

// handleAdminModels serves the llama.cpp model-management sub-resource:
//
//	GET  /admin/backends/{name}/models           list models with per-model status
//	POST /admin/backends/{name}/models/load      load a model (body {"model": ...})
//	POST /admin/backends/{name}/models/unload    unload a model (body {"model": ...})
//	POST /admin/backends/{name}/models/reload    refresh the server's model list
//
// It is only available for llama.cpp backends; other types get a 400. The
// model name goes in the JSON body (not the URL) because llama.cpp names can
// contain "/" and ":".
func (r *Router) handleAdminModels(w http.ResponseWriter, req *http.Request, b Backend, parts []string) {
	l, ok := b.(*LlamaCPP)
	if !ok {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "model management is only available for llamacpp backends"})
		return
	}
	sub := ""
	if len(parts) > 3 {
		sub = parts[3]
	}
	switch {
	case req.Method == http.MethodGet && sub == "":
		writeJSON(w, http.StatusOK, map[string]any{
			"backend": b.Name(),
			"models":  l.Models(),
			"status":  l.ModelStatuses(),
		})

	case req.Method == http.MethodPost && sub == "load":
		model, err := modelFromBody(req)
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
			return
		}
		if err := l.LoadModel(req.Context(), model); err != nil {
			writeJSON(w, http.StatusBadGateway, map[string]any{"error": err.Error()})
			return
		}
		l.Discover(req.Context())
		writeJSON(w, http.StatusOK, map[string]any{"backend": b.Name(), "model": model, "status": "loaded"})

	case req.Method == http.MethodPost && sub == "unload":
		model, err := modelFromBody(req)
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
			return
		}
		if err := l.UnloadModel(req.Context(), model); err != nil {
			writeJSON(w, http.StatusBadGateway, map[string]any{"error": err.Error()})
			return
		}
		l.Discover(req.Context())
		writeJSON(w, http.StatusOK, map[string]any{"backend": b.Name(), "model": model, "status": "unloaded"})

	case req.Method == http.MethodPost && sub == "reload":
		if err := l.ReloadModels(req.Context()); err != nil {
			writeJSON(w, http.StatusBadGateway, map[string]any{"error": err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"backend": b.Name(), "models": l.Models()})

	default:
		http.Error(w, "not found", http.StatusNotFound)
	}
}

// modelFromBody reads the "model" field from a JSON request body.
func modelFromBody(req *http.Request) (string, error) {
	var in struct {
		Model string `json:"model"`
	}
	if err := json.NewDecoder(req.Body).Decode(&in); err != nil {
		return "", fmt.Errorf("reading body: %w", err)
	}
	if in.Model == "" {
		return "", fmt.Errorf("model is required")
	}
	return in.Model, nil
}

// adminNotFound marks a target-resolution error to report as 404 (unknown
// model or backend) rather than 400 (malformed request).
type adminNotFound struct{ msg string }

func (e adminNotFound) Error() string { return e.msg }

// adminTargetIn is the parsed body of a shared load/unload request: the
// target is a "model" (resolved like request routing), a "backend"
// (whole-backend action), or "all" (every GPU backend; unload only).
type adminTargetIn struct {
	Model   string `json:"model"`
	Backend string `json:"backend"`
	All     bool   `json:"all"`
}

// readAdminTargetIn decodes the JSON body of a shared load/unload request.
// An empty body is allowed: it simply leaves every field unset.
func readAdminTargetIn(req *http.Request) (adminTargetIn, error) {
	var in adminTargetIn
	if req.Body != nil {
		if err := json.NewDecoder(req.Body).Decode(&in); err != nil && err != io.EOF {
			return in, fmt.Errorf("reading body: %w", err)
		}
	}
	return in, nil
}

// adminTarget resolves a model/backend target from a parsed request body:
// "model" resolves like request routing (alias -> backend/model -> bare
// name); "backend" names a backend directly (whole-backend action). At least
// one is required; "model" wins when both are given. Callers that accept
// "all" must handle it before calling this — it is not a target here.
func (r *Router) adminTarget(in adminTargetIn) (Backend, string, error) {
	if in.Model != "" {
		b, model, err := r.Resolve(in.Model)
		if err != nil {
			return nil, "", adminNotFound{err.Error()}
		}
		return b, model, nil
	}
	if in.Backend != "" {
		b, ok := r.backends[in.Backend]
		if !ok {
			return nil, "", adminNotFound{"unknown backend " + in.Backend}
		}
		return b, "", nil
	}
	return nil, "", fmt.Errorf(`either "model" or "backend" is required`)
}

// writeTargetError reports an adminTarget failure: 404 for an unknown
// model/backend, 400 otherwise.
func writeTargetError(w http.ResponseWriter, err error) {
	status := http.StatusBadRequest
	var nf adminNotFound
	if errors.As(err, &nf) {
		status = http.StatusNotFound
	}
	writeJSON(w, status, map[string]any{"error": err.Error()})
}

// handleAdminLoad serves POST /admin/load, the shared model-load endpoint:
// one uniform call across every backend type. The target comes from the body
// ("model", resolved like request routing, or "backend"). What "load" means
// per backend type:
//
//   - llamacpp:  the server's POST /models/load loads the model.
//   - koboldcpp: the admin API (reload_config) loads the model.
//   - command:   the process is started — for a command backend the process
//     is the model.
//   - remote:    400 — there is nothing local to load.
//
// Loading a GPU backend frees the GPU first, exactly like the request path:
// every other active GPU backend is released and any running job preempted,
// so the model loads into a free VRAM instead of contending with whatever
// holds it.
//
// The request path (/v1) is unchanged: it stays a pure proxy. This is an
// operator action on the control plane; the backend does the loading.
func (r *Router) handleAdminLoad(w http.ResponseWriter, req *http.Request) {
	if req.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	in, err := readAdminTargetIn(req)
	if err != nil {
		writeTargetError(w, err)
		return
	}
	if in.All {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": `"all" is only valid for POST /admin/unload`})
		return
	}
	b, model, err := r.adminTarget(in)
	if err != nil {
		writeTargetError(w, err)
		return
	}
	ctx := req.Context()
	owned := r.cfgs[b.Name()].Command != ""

	// Reject what cannot load before any side effect: a model-less load on
	// a model backend, or a load on a remote backend.
	switch b.(type) {
	case *LlamaCPP, *KoboldCPP:
		if model == "" {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": fmt.Sprintf(`load requires a "model" for %s backends (use /admin/backends/{name}/start to start the process)`, b.Type())})
			return
		}
	case *OpenAIBackend:
		if !owned {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": fmt.Sprintf("backend %s is remote (no command); there is nothing to load", b.Name())})
			return
		}
	}

	// Free the local GPU for this load, mirroring the request path: release
	// every other active GPU backend (kobold unloads, owned processes stop)
	// and any running job, so the model loads into a free GPU. Backends that
	// are still loading a model are waited for first (their API is down
	// mid-load).
	if r.cfgs[b.Name()].UsesGPU() {
		r.waitOtherLoads(b.Name(), r.cfg.SwapTimeout, req.Context())
		if req.Context().Err() != nil {
			return // client left while waiting: free nothing, load nothing
		}
		if r.jobs != nil {
			r.jobs.preempt()
		}
		r.freeOtherGPU(b)
	}

	switch bb := b.(type) {
	case *LlamaCPP:
		// The server's /models/load blocks while the model loads: keep other
		// backends' requests away for the duration.
		var end func()
		handoff := false
		if willLoad(bb, model) {
			end = r.beginLoad(b.Name())
			defer func() {
				if !handoff {
					end()
				}
			}()
		}
		if owned {
			if err := bb.EnsureLoaded(ctx, ""); err != nil {
				writeJSON(w, http.StatusBadGateway, map[string]any{"error": err.Error()})
				return
			}
		}
		if err := bb.LoadModel(ctx, model); err != nil {
			writeJSON(w, http.StatusBadGateway, map[string]any{"error": err.Error()})
			if end != nil && req.Context().Err() != nil {
				// The caller gave up mid-load: the server may still be
				// loading with its API down. Keep the window open until it
				// answers again.
				handoff = true
				go r.trackLoadUntilResponsive(bb, end)
			}
			return
		}
		bb.Discover(ctx)
		writeJSON(w, http.StatusOK, map[string]any{"backend": b.Name(), "model": model, "status": "loaded", "state": b.State().String()})

	case *KoboldCPP:
		if owned {
			if err := bb.EnsureLoaded(ctx, ""); err != nil {
				writeJSON(w, http.StatusBadGateway, map[string]any{"error": err.Error()})
				return
			}
		}
		if err := bb.LoadModel(ctx, model); err != nil {
			writeJSON(w, http.StatusBadGateway, map[string]any{"error": err.Error()})
			return
		}
		// koboldcpp loads asynchronously: the request was accepted, the
		// model appears in GET /admin/backends once it is up.
		bb.Discover(ctx)
		writeJSON(w, http.StatusOK, map[string]any{"backend": b.Name(), "model": model, "status": "loading", "state": b.State().String()})

	case *OpenAIBackend:
		// The process is the model: starting it is the load.
		if err := bb.EnsureLoaded(ctx, ""); err != nil {
			writeJSON(w, http.StatusBadGateway, map[string]any{"error": err.Error()})
			return
		}
		bb.Discover(ctx)
		writeJSON(w, http.StatusOK, map[string]any{"backend": b.Name(), "model": model, "status": "started", "state": b.State().String()})

	default:
		writeJSON(w, http.StatusNotImplemented, map[string]any{"error": fmt.Sprintf("load is not supported for %q backends", b.Type())})
	}
}

// handleAdminUnload serves POST /admin/unload, the shared model-unload
// endpoint: one uniform call across every backend type. The target comes
// from the body ("model", "backend", or {"all": true} to free every GPU
// backend at once). What "unload" means per backend type:
//
//   - llamacpp:  the server's model API unloads the named model — or every
//     loaded model when no model is given; the process stays up.
//   - koboldcpp: the admin API unloads the loaded model; the process stays up.
//   - command:   the process is stopped — for a command backend the process
//     is the model, so stopping it is what frees the GPU.
//   - remote:    400 — there is nothing local to unload.
func (r *Router) handleAdminUnload(w http.ResponseWriter, req *http.Request) {
	if req.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	in, err := readAdminTargetIn(req)
	if err != nil {
		writeTargetError(w, err)
		return
	}
	if in.All {
		if in.Model != "" || in.Backend != "" {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": `"all" cannot be combined with "model" or "backend"`})
			return
		}
		r.handleUnloadAll(w, req)
		return
	}
	b, model, err := r.adminTarget(in)
	if err != nil {
		writeTargetError(w, err)
		return
	}
	ctx := req.Context()
	owned := r.cfgs[b.Name()].Command != ""

	switch bb := b.(type) {
	case *LlamaCPP:
		if model != "" {
			if err := bb.UnloadModel(ctx, model); err != nil {
				writeJSON(w, http.StatusBadGateway, map[string]any{"error": err.Error()})
				return
			}
		} else {
			// Backend-level: FreeGPU unloads every loaded model. Refresh
			// first — it acts on the tracked per-model status.
			bb.Discover(ctx)
			if err := bb.FreeGPU(ctx); err != nil {
				writeJSON(w, http.StatusBadGateway, map[string]any{"error": err.Error()})
				return
			}
		}
		bb.Discover(ctx)
		writeJSON(w, http.StatusOK, map[string]any{"backend": b.Name(), "model": model, "status": "unloaded", "state": b.State().String()})

	case *KoboldCPP:
		// FreeGPU only acts on the model the router tracks as loaded, and
		// it may have been loaded (or changed) since the last discovery —
		// refresh first so the unload targets what is actually loaded.
		b.Discover(ctx)
		loaded := bb.LoadedModel()
		if b.State() == StateStopped {
			// The owned process is dead (or was never started): its VRAM is
			// gone with it, and the admin API is unreachable — FreeGPU would
			// only time out against it.
			writeJSON(w, http.StatusOK, map[string]any{"backend": b.Name(), "model": loaded, "status": "stopped", "state": b.State().String()})
			return
		}
		if err := bb.FreeGPU(ctx); err != nil {
			writeJSON(w, http.StatusBadGateway, map[string]any{"error": err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"backend": b.Name(), "model": loaded, "status": "unloaded", "state": b.State().String()})

	case *OpenAIBackend:
		if !owned {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": fmt.Sprintf("backend %s is remote (no command); there is nothing to unload", b.Name())})
			return
		}
		// The process is the model: stopping it frees the GPU.
		bb.StopProcess()
		writeJSON(w, http.StatusOK, map[string]any{"backend": b.Name(), "model": model, "status": "stopped", "state": b.State().String()})

	default:
		writeJSON(w, http.StatusNotImplemented, map[string]any{"error": fmt.Sprintf("unload is not supported for %q backends", b.Type())})
	}
}

// unloadAllResult is one backend's outcome in a global unload.
type unloadAllResult struct {
	Backend string `json:"backend"`
	Model   string `json:"model,omitempty"`
	Status  string `json:"status"`
	State   string `json:"state"`
	Error   string `json:"error,omitempty"`
}

// handleUnloadAll serves the global form of POST /admin/unload ({"all": true}):
// free every GPU backend in one call — koboldcpp and llama.cpp backends unload
// their models (processes stay up), owned command backends stop their
// processes, remote backends are skipped (they hold no local VRAM). It is
// best-effort: one backend failing does not stop the others, and the response
// always lists every GPU backend with its outcome. Jobs are not touched: they
// only run while the GPU is idle, so there is nothing to free from them.
func (r *Router) handleUnloadAll(w http.ResponseWriter, req *http.Request) {
	ctx := req.Context()
	results := []unloadAllResult{}
	for _, name := range r.order {
		if !r.cfgs[name].UsesGPU() {
			continue
		}
		res := unloadAllResult{Backend: name}
		switch bb := r.backends[name].(type) {
		case *KoboldCPP:
			// FreeGPU only acts on the model the router tracks as loaded, and
			// it may have been loaded (or changed) since the last discovery —
			// refresh first so the unload targets what is actually loaded.
			bb.Discover(ctx)
			res.Model = bb.LoadedModel()
			if r.backends[name].State() == StateStopped {
				// The owned process is dead (or was never started): its VRAM
				// is gone with it, and the admin API is unreachable — FreeGPU
				// would only time out against it.
				res.Status = "stopped"
			} else if err := bb.FreeGPU(ctx); err != nil {
				res.Status, res.Error = "error", err.Error()
			} else {
				res.Status = "unloaded"
			}
		case *LlamaCPP:
			// FreeGPU acts on the tracked per-model status — refresh first.
			bb.Discover(ctx)
			if err := bb.FreeGPU(ctx); err != nil {
				res.Status, res.Error = "error", err.Error()
			} else {
				res.Status = "unloaded"
			}
		case *OpenAIBackend:
			// The process is the model: stopping it frees the GPU. (UsesGPU
			// for an openai backend implies it is owned.)
			bb.StopProcess()
			res.Status = "stopped"
		default:
			continue
		}
		res.State = r.backends[name].State().String()
		results = append(results, res)
	}
	writeJSON(w, http.StatusOK, map[string]any{"backends": results})
}

func (r *Router) handleAdminJobs(w http.ResponseWriter, req *http.Request, parts []string) {
	if r.jobs == nil || len(r.jobs.jobs) == 0 {
		writeJSON(w, http.StatusServiceUnavailable, map[string]any{"error": "no jobs configured"})
		return
	}
	if len(parts) == 1 {
		if req.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		r.jobs.handleList(w)
		return
	}
	name := parts[1]
	action := ""
	if len(parts) > 2 {
		action = parts[2]
	}
	switch {
	case req.Method == http.MethodGet && action == "":
		r.jobs.handleOne(w, name)
	case req.Method == http.MethodGet && action == "logs":
		r.jobs.handleLogs(w, req, name)
	case req.Method == http.MethodPost && action == "run":
		if err := r.jobs.runNow(name); err != nil {
			writeJSON(w, http.StatusServiceUnavailable, map[string]any{"error": err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"job": name, "status": "started"})
	default:
		http.Error(w, "not found", http.StatusNotFound)
	}
}

func (r *Router) handleAdminList(w http.ResponseWriter) {
	type info struct {
		Name         string   `json:"name"`
		Type         string   `json:"type"`
		State        string   `json:"state"`
		LoadedModel  string   `json:"loaded_model,omitempty"`
		Models       []string `json:"models"`
		PID          int      `json:"pid,omitempty"`
		Owned        bool     `json:"owned"`
		LastActivity string   `json:"last_activity"`
	}
	out := []info{}
	for _, name := range r.order {
		b := r.backends[name]
		m := []string{}
		for _, mm := range b.Models() {
			m = append(m, mm.Name)
		}
		out = append(out, info{
			Name:         name,
			Type:         b.Type(),
			State:        b.State().String(),
			LoadedModel:  b.LoadedModel(),
			Models:       m,
			PID:          b.PID(),
			Owned:        r.cfgs[name].Command != "",
			LastActivity: b.LastActivity().Format(time.RFC3339),
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{"backends": out})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}
