// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/robfig/cron/v3"
)

// --- mock koboldcpp ---

type mockKCPP struct {
	mu          sync.Mutex
	loaded      string
	options     []string
	reloadDelay time.Duration
	reloads     int
	// When set, /api/v1/model answers 200 with an empty result while
	// nothing is loaded. By default it answers the "inactive" sentinel,
	// which is what real koboldcpp does.
	emptyResultWhenUnloaded bool
	// When set, /api/v1/model always answers the protected-model sentinel
	// (what koboldcpp returns when --password is set and the key is bad).
	protected bool
}

func (m *mockKCPP) handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/api/admin/list_options", func(w http.ResponseWriter, _ *http.Request) {
		m.mu.Lock()
		opts := append([]string{}, m.options...)
		m.mu.Unlock()
		json.NewEncoder(w).Encode(opts)
	})
	mux.HandleFunc("/api/v1/model", func(w http.ResponseWriter, _ *http.Request) {
		m.mu.Lock()
		loaded := m.loaded
		empty := m.emptyResultWhenUnloaded
		protected := m.protected
		m.mu.Unlock()
		if protected {
			json.NewEncoder(w).Encode(map[string]any{"result": "koboldcpp/protected-model"})
			return
		}
		if loaded == "" {
			if empty {
				json.NewEncoder(w).Encode(map[string]any{"result": ""})
				return
			}
			// Real koboldcpp answers 200 with the "inactive" sentinel.
			json.NewEncoder(w).Encode(map[string]any{"result": "inactive"})
			return
		}
		json.NewEncoder(w).Encode(map[string]any{"result": loaded})
	})
	mux.HandleFunc("/api/admin/reload_config", func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			Filename       string `json:"filename"`
			OverrideConfig string `json:"overrideconfig"`
			BaseConfig     string `json:"baseconfig"`
		}
		json.NewDecoder(r.Body).Decode(&in)
		m.mu.Lock()
		m.reloads++
		m.mu.Unlock()
		w.WriteHeader(http.StatusOK)
		json.NewEncoder(w).Encode(map[string]any{"success": true})
		go func() {
			time.Sleep(m.reloadDelay)
			m.mu.Lock()
			if in.Filename == "unload_model" {
				m.loaded = ""
			} else {
				m.loaded = in.Filename
			}
			m.mu.Unlock()
		}()
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model  string `json:"model"`
			Stream bool   `json:"stream"`
		}
		json.NewDecoder(r.Body).Decode(&req)
		m.mu.Lock()
		loaded := m.loaded
		// Koboldcpp loads the requested model itself when nothing is loaded.
		if loaded == "" && req.Model != "" {
			m.loaded = req.Model
			loaded = req.Model
		}
		m.mu.Unlock()
		if loaded == "" {
			w.WriteHeader(http.StatusServiceUnavailable)
			fmt.Fprint(w, `{"error":"no model loaded"}`)
			return
		}
		if req.Stream {
			w.Header().Set("Content-Type", "text/event-stream")
			fl := w.(http.Flusher)
			fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hello from %s\"}}]}\n\n", loaded)
			fl.Flush()
			fmt.Fprint(w, "data: [DONE]\n\n")
			fl.Flush()
			return
		}
		json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{"message": map[string]any{"role": "assistant", "content": "hello from " + loaded}}},
		})
	})
	// A non-completion endpoint (Responses API) to prove the router routes
	// arbitrary OpenAI paths, not just chat/completions.
	mux.HandleFunc("/v1/responses", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model string `json:"model"`
		}
		json.NewDecoder(r.Body).Decode(&req)
		json.NewEncoder(w).Encode(map[string]any{"model": req.Model, "ok": true})
	})
	return mux
}

// --- helpers ---

func doRequest(t *testing.T, r *Router, method, path, body string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(method, path, strings.NewReader(body))
	w := httptest.NewRecorder()
	if strings.HasPrefix(path, "/admin") {
		r.HandleAdmin(w, req)
	} else {
		r.HandleV1(w, req)
	}
	return w
}

func chatBody(model string, stream bool) string {
	return fmt.Sprintf(`{"model":%q,"stream":%v,"messages":[{"role":"user","content":"hi"}]}`, model, stream)
}

func TestKoboldCPPLoadNoSwapUnload(t *testing.T) {
	mock := &mockKCPP{options: []string{"A.kcppt", "B.kcppt"}, reloadDelay: 200 * time.Millisecond}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{
		Backends: []BackendConfig{{Name: "kobold", Type: "koboldcpp", BaseURL: srv.URL}},
		Aliases:  map[string]string{"a": "kobold/A.kcppt"},
	}
	cfg.SwapTimeout = 30 * time.Second
	r := NewRouter(cfg)
	if err := r.backends["kobold"].Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}

	// Model list is discovered from the backend, not the config.
	rec := doRequest(t, r, "GET", "/v1/models", "")
	var list struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(rec.Body).Decode(&list); err != nil {
		t.Fatalf("decode models: %v", err)
	}
	ids := map[string]bool{}
	for _, m := range list.Data {
		ids[m.ID] = true
	}
	if !ids["A.kcppt"] || !ids["B.kcppt"] {
		t.Fatalf("expected A.kcppt and B.kcppt in model list, got %v", ids)
	}

	// First request: koboldcpp loads the model itself (the router does not
	// issue a load). Refresh the tracked state, then check the loaded name.
	rec = doRequest(t, r, "POST", "/v1/chat/completions", chatBody("a", false))
	if rec.Code != 200 {
		t.Fatalf("chat A: status %d: %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), "hello from A.kcppt") {
		t.Fatalf("chat A: unexpected body %s", rec.Body.String())
	}
	if err := r.backends["kobold"].Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}
	if got := r.backends["kobold"].LoadedModel(); got != "A.kcppt" {
		t.Fatalf("loaded model = %q, want A.kcppt", got)
	}

	// Second request for B does NOT swap: a model (A) is already loaded, so
	// the router forwards and lets koboldcpp do its own model routing. The
	// response is served by the loaded model (A), not B.
	rec = doRequest(t, r, "POST", "/v1/chat/completions", chatBody("B.kcppt", false))
	if rec.Code != 200 {
		t.Fatalf("chat B: status %d: %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), "hello from A.kcppt") {
		t.Fatalf("chat B: expected no-swap (served by loaded A.kcppt), got %s", rec.Body.String())
	}

	// Streaming passes through.
	rec = doRequest(t, r, "POST", "/v1/chat/completions", chatBody("B.kcppt", true))
	if rec.Code != 200 {
		t.Fatalf("stream: status %d: %s", rec.Code, rec.Body.String())
	}
	if ct := rec.Header().Get("Content-Type"); ct != "text/event-stream" {
		t.Fatalf("stream content-type = %q", ct)
	}
	if !strings.Contains(rec.Body.String(), "data: [DONE]") {
		t.Fatalf("stream body missing [DONE]: %s", rec.Body.String())
	}

	// Unknown model -> 404.
	rec = doRequest(t, r, "POST", "/v1/chat/completions", chatBody("nope.kcppt", false))
	if rec.Code != 404 {
		t.Fatalf("unknown model: status %d, want 404", rec.Code)
	}

	// Admin: unload.
	rec = doRequest(t, r, "POST", "/admin/backends/kobold/unload", "")
	if rec.Code != 200 {
		t.Fatalf("unload: status %d: %s", rec.Code, rec.Body.String())
	}
	mock.mu.Lock()
	loaded := mock.loaded
	mock.mu.Unlock()
	if loaded != "" {
		t.Fatalf("mock still has model loaded: %q", loaded)
	}

	// Admin: list shows state.
	rec = doRequest(t, r, "GET", "/admin/backends", "")
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"name":"kobold"`) {
		t.Fatalf("admin list: %d %s", rec.Code, rec.Body.String())
	}
}

func TestKoboldCPPLoadedGGUFNameInList(t *testing.T) {
	// The loaded model is reported by its GGUF name (with a "koboldcpp/"
	// prefix), which is not a .kcppt in list_options. The router must add
	// it to the model list (prefix stripped) so the running model can be
	// requested without a 404, and must not swap when it is requested.
	mock := &mockKCPP{
		options: []string{"A.kcppt"},
		loaded:  "koboldcpp/MyModel-Q4_K_M",
	}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{Name: "kobold", Type: "koboldcpp", BaseURL: srv.URL}}}
	cfg.SwapTimeout = 30 * time.Second
	r := NewRouter(cfg)
	if err := r.backends["kobold"].Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}

	rec := doRequest(t, r, "GET", "/v1/models", "")
	var list struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(rec.Body).Decode(&list); err != nil {
		t.Fatalf("decode models: %v", err)
	}
	ids := map[string]bool{}
	for _, m := range list.Data {
		ids[m.ID] = true
	}
	if !ids["MyModel-Q4_K_M"] {
		t.Fatalf("expected loaded GGUF name MyModel-Q4_K_M in model list, got %v", ids)
	}
	if ids["koboldcpp/MyModel-Q4_K_M"] {
		t.Fatalf("model list should not contain the prefixed name")
	}

	// Requesting the GGUF name works (no 404) and does not swap.
	rec = doRequest(t, r, "POST", "/v1/chat/completions", chatBody("MyModel-Q4_K_M", false))
	if rec.Code != 200 {
		t.Fatalf("chat GGUF name: status %d: %s", rec.Code, rec.Body.String())
	}
	mock.mu.Lock()
	reloads := mock.reloads
	mock.mu.Unlock()
	if reloads != 0 {
		t.Fatalf("requesting the loaded model issued %d reloads, want 0 (no swap)", reloads)
	}
}

func TestKoboldCPPConcurrentRequestsQueueBehindOneSwap(t *testing.T) {
	mock := &mockKCPP{options: []string{"A.kcppt"}, reloadDelay: 500 * time.Millisecond}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{Name: "kobold", Type: "koboldcpp", BaseURL: srv.URL}}}
	cfg.SwapTimeout = 30 * time.Second
	r := NewRouter(cfg)
	if err := r.backends["kobold"].Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}

	var wg sync.WaitGroup
	errs := make(chan error, 5)
	for i := 0; i < 5; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			rec := doRequest(t, r, "POST", "/v1/chat/completions", chatBody("A.kcppt", false))
			if rec.Code != 200 {
				errs <- fmt.Errorf("status %d: %s", rec.Code, rec.Body.String())
				return
			}
			if !strings.Contains(rec.Body.String(), "hello from A.kcppt") {
				errs <- fmt.Errorf("unexpected body %s", rec.Body.String())
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
}

// --- mock openai backend ---

func TestOpenAIForwardAndAlias(t *testing.T) {
	var gotModel string
	oa := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			json.NewEncoder(w).Encode(map[string]any{"data": []map[string]any{{"id": "gpt-test"}}})
		case "/v1/chat/completions":
			var req struct {
				Model string `json:"model"`
			}
			json.NewDecoder(r.Body).Decode(&req)
			gotModel = req.Model
			json.NewEncoder(w).Encode(map[string]any{
				"choices": []map[string]any{{"message": map[string]any{"content": "ok"}}},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer oa.Close()

	cfg := &Config{
		Backends: []BackendConfig{{Name: "cloud", Type: "openai", BaseURL: oa.URL + "/v1"}},
		Aliases:  map[string]string{"gpt": "cloud/gpt-test"},
	}
	r := NewRouter(cfg)
	if err := r.backends["cloud"].Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}

	rec := doRequest(t, r, "POST", "/v1/chat/completions", chatBody("gpt", false))
	if rec.Code != 200 {
		t.Fatalf("chat: status %d: %s", rec.Code, rec.Body.String())
	}
	if gotModel != "gpt-test" {
		t.Fatalf("backend saw model %q, want gpt-test", gotModel)
	}
}

func TestKoboldCPPGenericEndpoint(t *testing.T) {
	// A non-completion endpoint (the Responses API) is routed to the backend
	// and the model is rewritten, proving the router handles arbitrary
	// OpenAI paths, not just chat/completions.
	mock := &mockKCPP{options: []string{"A.kcppt"}}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{Name: "kobold", Type: "koboldcpp", BaseURL: srv.URL}}}
	r := NewRouter(cfg)
	if err := r.backends["kobold"].Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}

	rec := doRequest(t, r, "POST", "/v1/responses", `{"model":"A.kcppt","input":"hi"}`)
	if rec.Code != 200 {
		t.Fatalf("responses: status %d: %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), `"model":"A.kcppt"`) {
		t.Fatalf("responses body: %s", rec.Body.String())
	}
}

func TestGenericPassthrough(t *testing.T) {
	// The router is a transparent proxy: it routes any OpenAI path, preserves
	// method/path/query, rewrites the model when present, aggregates the model
	// list, serves single-model lookups, and falls back to the first backend
	// for model-less requests.
	type got struct {
		method string
		path   string
		model  string
	}
	var mu sync.Mutex
	var last got
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var model string
		if r.Body != nil {
			var p map[string]any
			json.NewDecoder(r.Body).Decode(&p)
			model, _ = p["model"].(string)
		}
		mu.Lock()
		last = got{method: r.Method, path: r.URL.Path, model: model}
		mu.Unlock()
		switch {
		case r.URL.Path == "/v1/models":
			json.NewEncoder(w).Encode(map[string]any{"data": []map[string]any{{"id": "m1"}}})
		case strings.HasPrefix(r.URL.Path, "/v1/models/"):
			json.NewEncoder(w).Encode(map[string]any{"id": strings.TrimPrefix(r.URL.Path, "/v1/models/"), "object": "model"})
		default:
			json.NewEncoder(w).Encode(map[string]any{"ok": true, "model": model})
		}
	}))
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{Name: "cloud", Type: "openai", BaseURL: srv.URL + "/v1"}}}
	r := NewRouter(cfg)
	if err := r.backends["cloud"].Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}

	// POST /v1/responses with a model: routed, model rewritten, method+path kept.
	rec := doRequest(t, r, "POST", "/v1/responses", `{"model":"m1","input":"hi"}`)
	if rec.Code != 200 {
		t.Fatalf("responses: status %d: %s", rec.Code, rec.Body.String())
	}
	mu.Lock()
	if last.method != "POST" || last.path != "/v1/responses" || last.model != "m1" {
		t.Fatalf("responses: backend saw %s %s model=%q", last.method, last.path, last.model)
	}
	mu.Unlock()

	// GET /v1/models/{id}: single model retrieve.
	rec = doRequest(t, r, "GET", "/v1/models/m1", "")
	if rec.Code != 200 {
		t.Fatalf("model retrieve: status %d: %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), `"id":"m1"`) {
		t.Fatalf("model retrieve body: %s", rec.Body.String())
	}

	// GET /v1/files (no model): routed to the default backend.
	rec = doRequest(t, r, "GET", "/v1/files", "")
	if rec.Code != 200 {
		t.Fatalf("files: status %d: %s", rec.Code, rec.Body.String())
	}
	mu.Lock()
	if last.method != "GET" || last.path != "/v1/files" {
		t.Fatalf("files: backend saw %s %s", last.method, last.path)
	}
	mu.Unlock()

	// Root-level path without the /v1 prefix is normalized to /v1 for the backend.
	rec = doRequest(t, r, "POST", "/responses", `{"model":"m1","input":"hi"}`)
	if rec.Code != 200 {
		t.Fatalf("root responses: status %d: %s", rec.Code, rec.Body.String())
	}
	mu.Lock()
	if last.path != "/v1/responses" {
		t.Fatalf("root responses: backend saw path %s, want /v1/responses", last.path)
	}
	mu.Unlock()

	// Unknown model in a model-bearing request -> 404.
	rec = doRequest(t, r, "POST", "/v1/responses", `{"model":"nope","input":"hi"}`)
	if rec.Code != 404 {
		t.Fatalf("unknown model: status %d, want 404", rec.Code)
	}
}

// flakyBackend fails its first N Forward calls with failErr, then succeeds.
// Only Name and Forward are used; the embedded interface is never called.
type flakyBackend struct {
	Backend
	fails   int
	calls   int
	failErr error
}

func (f *flakyBackend) Name() string { return "flaky" }

func (f *flakyBackend) Forward(ctx context.Context, method, subpath string, body []byte, headers http.Header) (*http.Response, error) {
	f.calls++
	if f.calls <= f.fails {
		return nil, f.failErr
	}
	rec := httptest.NewRecorder()
	rec.Header().Set("Content-Type", "application/json")
	rec.WriteString(`{"ok":true}`)
	return rec.Result(), nil
}

func TestForwardWithRetry(t *testing.T) {
	stale := &url.Error{Op: "Post", URL: "http://flaky/v1/x", Err: errors.New("http: server closed idle connection")}

	// Transient (stale keep-alive) error: retried once, then succeeds.
	f := &flakyBackend{fails: 1, failErr: stale}
	resp, err := forwardWithRetry(context.Background(), f, "POST", "/chat/completions", []byte(`{}`), nil)
	if err != nil {
		t.Fatalf("transient: %v", err)
	}
	if resp.StatusCode != 200 || f.calls != 2 {
		t.Fatalf("transient: status=%d calls=%d, want 200/2", resp.StatusCode, f.calls)
	}

	// Non-transient error: NOT retried.
	g := &flakyBackend{fails: 1, failErr: errors.New("boom")}
	if _, err := forwardWithRetry(context.Background(), g, "POST", "/x", nil, nil); err == nil {
		t.Fatalf("non-transient: expected an error")
	}
	if g.calls != 1 {
		t.Fatalf("non-transient: Forward called %d times, want 1 (no retry)", g.calls)
	}

	// Transient error that also fails on the retry: give up after one retry.
	h := &flakyBackend{fails: 5, failErr: &url.Error{Op: "Post", URL: "http://flaky/v1/x", Err: errors.New("broken pipe")}}
	if _, err := forwardWithRetry(context.Background(), h, "POST", "/x", nil, nil); err == nil {
		t.Fatalf("persistent: expected an error")
	}
	if h.calls != 2 {
		t.Fatalf("persistent: Forward called %d times, want 2 (one retry then give up)", h.calls)
	}
}

func TestBodySizeLimit(t *testing.T) {
	// The request-body cap is a config option (max_body_bytes). A body over
	// the cap is rejected with 413 instead of being read into memory
	// (memory-exhaustion DoS guard); a body under it is accepted.
	mock := &mockKCPP{options: []string{"A.kcppt"}}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{
		Backends:     []BackendConfig{{Name: "kobold", Type: "koboldcpp", BaseURL: srv.URL}},
		MaxBodyBytes: 1024, // small cap so the test stays fast
	}
	r := NewRouter(cfg)
	if err := r.backends["kobold"].Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}

	// Over the cap -> 413.
	big := strings.Repeat("a", 1025)
	rec := doRequest(t, r, "POST", "/v1/chat/completions", big)
	if rec.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized body: status %d, want 413", rec.Code)
	}

	// Under the cap -> accepted.
	rec = doRequest(t, r, "POST", "/v1/chat/completions", chatBody("A.kcppt", false))
	if rec.Code != 200 {
		t.Fatalf("small body: status %d, want 200: %s", rec.Code, rec.Body.String())
	}
}

func TestKoboldCPPUnloadWithEmptyModelID(t *testing.T) {
	// Regression: koboldcpp answers 200 with an empty result on
	// /api/v1/model when nothing is loaded; FreeGPU must still confirm
	// the unload.
	mock := &mockKCPP{options: []string{"A.kcppt"}, reloadDelay: 100 * time.Millisecond, emptyResultWhenUnloaded: true}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{Name: "kobold", Type: "koboldcpp", BaseURL: srv.URL}}}
	cfg.SwapTimeout = 30 * time.Second
	r := NewRouter(cfg)
	if err := r.backends["kobold"].Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}
	k := r.backends["kobold"].(*KoboldCPP)

	// Load the model by sending a request (koboldcpp loads it itself; the
	// router does not issue a load). Then refresh the tracked state.
	rec := doRequest(t, r, "POST", "/v1/chat/completions", chatBody("A.kcppt", false))
	if rec.Code != 200 {
		t.Fatalf("chat: status %d: %s", rec.Code, rec.Body.String())
	}
	if err := k.Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}
	if k.State() != StateReady {
		t.Fatalf("state = %v, want ready", k.State())
	}
	if k.LoadedModel() != "A.kcppt" {
		t.Fatalf("loaded model = %q, want A.kcppt", k.LoadedModel())
	}

	if err := k.FreeGPU(context.Background()); err != nil {
		t.Fatalf("free GPU: %v", err)
	}
	if k.State() != StateUnloaded {
		t.Fatalf("state = %v, want unloaded", k.State())
	}
	if k.LoadedModel() != "" {
		t.Fatalf("loaded model = %q, want empty", k.LoadedModel())
	}
}

func TestKoboldCPPInactiveSentinel(t *testing.T) {
	// Regression: koboldcpp answers 200 with {"result":"inactive"} on
	// /api/v1/model while nothing is loaded. The router must treat that as
	// unloaded: no phantom model in the list, and no repeated unloads.
	mock := &mockKCPP{options: []string{"A.kcppt"}, reloadDelay: 100 * time.Millisecond}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{Name: "kobold", Type: "koboldcpp", BaseURL: srv.URL}}}
	cfg.SwapTimeout = 30 * time.Second
	r := NewRouter(cfg)
	k := r.backends["kobold"].(*KoboldCPP)
	if err := k.Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}
	if k.State() != StateUnloaded {
		t.Fatalf("state = %v, want unloaded", k.State())
	}
	if k.LoadedModel() != "" {
		t.Fatalf("loaded model = %q, want empty", k.LoadedModel())
	}
	for _, m := range k.Models() {
		if m.Name == "inactive" {
			t.Fatalf("model list contains phantom %q", m.Name)
		}
	}

	// Load a model (koboldcpp loads it itself), refresh state, unload.
	rec := doRequest(t, r, "POST", "/v1/chat/completions", chatBody("A.kcppt", false))
	if rec.Code != 200 {
		t.Fatalf("chat: status %d: %s", rec.Code, rec.Body.String())
	}
	if err := k.Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}
	if k.LoadedModel() != "A.kcppt" {
		t.Fatalf("loaded model = %q, want A.kcppt", k.LoadedModel())
	}
	if err := k.FreeGPU(context.Background()); err != nil {
		t.Fatalf("free GPU: %v", err)
	}
	if k.State() != StateUnloaded {
		t.Fatalf("state = %v, want unloaded", k.State())
	}

	// Unloading an already-unloaded backend must not send another
	// reload_config request.
	mock.mu.Lock()
	reloads := mock.reloads
	mock.mu.Unlock()
	if err := k.FreeGPU(context.Background()); err != nil {
		t.Fatalf("second free GPU: %v", err)
	}
	mock.mu.Lock()
	reloads2 := mock.reloads
	mock.mu.Unlock()
	if reloads2 != reloads {
		t.Fatalf("second free GPU issued %d reloads, want 0", reloads2-reloads)
	}
}

func TestKoboldCPPProtectedModelSentinel(t *testing.T) {
	// With --password set and a bad/missing admin key, /api/v1/model
	// answers the protected sentinel. The router must not treat that as
	// "nothing loaded" (which would reload on every request) and must not
	// attempt swaps it cannot verify.
	mock := &mockKCPP{options: []string{"A.kcppt"}, reloadDelay: 100 * time.Millisecond, protected: true}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{Name: "kobold", Type: "koboldcpp", BaseURL: srv.URL}}}
	cfg.SwapTimeout = 30 * time.Second
	r := NewRouter(cfg)
	k := r.backends["kobold"].(*KoboldCPP)
	if err := k.Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}
	if k.State() != StateReady {
		t.Fatalf("state = %v, want ready (sentinel means a model is loaded)", k.State())
	}

	if err := k.EnsureLoaded(context.Background(), "A.kcppt"); err != nil {
		t.Fatalf("ensure loaded: %v", err)
	}
	mock.mu.Lock()
	reloads := mock.reloads
	mock.mu.Unlock()
	if reloads != 0 {
		t.Fatalf("ensure loaded issued %d reloads, want 0 (swap unverifiable while protected)", reloads)
	}
}

func TestAuth(t *testing.T) {
	mock := &mockKCPP{options: []string{"A.kcppt"}}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{
		Backends: []BackendConfig{{Name: "kobold", Type: "koboldcpp", BaseURL: srv.URL}},
		APIKeys:  []string{"secret-key"},
	}
	cfg.SwapTimeout = 30 * time.Second
	r := NewRouter(cfg)
	if err := r.backends["kobold"].Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}

	// No key -> 401 on /v1.
	rec := doRequest(t, r, "GET", "/v1/models", "")
	if rec.Code != 401 {
		t.Fatalf("no key: status %d, want 401", rec.Code)
	}

	// Wrong key -> 401.
	req := httptest.NewRequest("GET", "/v1/models", nil)
	req.Header.Set("Authorization", "Bearer wrong")
	w := httptest.NewRecorder()
	r.HandleV1(w, req)
	if w.Code != 401 {
		t.Fatalf("wrong key: status %d, want 401", w.Code)
	}

	// Correct key via Bearer -> 200.
	req = httptest.NewRequest("GET", "/v1/models", nil)
	req.Header.Set("Authorization", "Bearer secret-key")
	w = httptest.NewRecorder()
	r.HandleV1(w, req)
	if w.Code != 200 {
		t.Fatalf("bearer key: status %d, want 200: %s", w.Code, w.Body.String())
	}

	// Correct key via x-api-key -> 200.
	req = httptest.NewRequest("GET", "/v1/models", nil)
	req.Header.Set("X-Api-Key", "secret-key")
	w = httptest.NewRecorder()
	r.HandleV1(w, req)
	if w.Code != 200 {
		t.Fatalf("x-api-key: status %d, want 200", w.Code)
	}

	// Admin API is protected too.
	rec = doRequest(t, r, "GET", "/admin/backends", "")
	if rec.Code != 401 {
		t.Fatalf("admin no key: status %d, want 401", rec.Code)
	}
	rec = doRequest(t, r, "POST", "/admin/backends/kobold/unload", "")
	if rec.Code != 401 {
		t.Fatalf("admin post no key: status %d, want 401", rec.Code)
	}
	rec = doRequest(t, r, "POST", "/admin/load", `{"model":"A.kcppt"}`)
	if rec.Code != 401 {
		t.Fatalf("admin load no key: status %d, want 401", rec.Code)
	}
	rec = doRequest(t, r, "POST", "/admin/unload", `{"backend":"kobold"}`)
	if rec.Code != 401 {
		t.Fatalf("admin unload no key: status %d, want 401", rec.Code)
	}
}

func TestSplitCommand(t *testing.T) {
	cases := map[string][]string{
		`koboldcpp -m model.gguf --openai -port 5001`: {
			"koboldcpp", "-m", "model.gguf", "--openai", "-port", "5001",
		},
		`vllm serve "/models/my model.gguf" --port 8000`: {
			"vllm", "serve", "/models/my model.gguf", "--port", "8000",
		},
		`  spaced   out  `: {"spaced", "out"},
		"":                 {},
	}
	for in, want := range cases {
		got := splitCommand(in)
		if fmt.Sprint(got) != fmt.Sprint(want) {
			t.Errorf("splitCommand(%q) = %v, want %v", in, got, want)
		}
	}
}

func TestResolveBareNameAcrossBackends(t *testing.T) {
	cfg := &Config{
		Backends: []BackendConfig{
			{Name: "a", Type: "openai", BaseURL: "http://127.0.0.1:1/v1"},
			{Name: "b", Type: "openai", BaseURL: "http://127.0.0.1:2/v1"},
		},
	}
	r := NewRouter(cfg)
	for name, owner := range map[string]string{"a": "a", "b": "b"} {
		oa := r.backends[name].(*OpenAIBackend)
		oa.stateMu.Lock()
		oa.models = []Model{{Name: "shared", Backend: owner}}
		oa.stateMu.Unlock()
	}

	b, model, err := r.Resolve("shared")
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if b.Name() != "a" || model != "shared" {
		t.Fatalf("resolved %s/%s, want a/shared (first backend wins)", b.Name(), model)
	}

	b, model, err = r.Resolve("b/shared")
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if b.Name() != "b" || model != "shared" {
		t.Fatalf("resolved %s/%s, want b/shared", b.Name(), model)
	}
}

func TestUsesGPU(t *testing.T) {
	// GPU by locality: koboldcpp always, openai only when owned (command set).
	cases := []struct {
		name string
		cfg  BackendConfig
		want bool
	}{
		{"koboldcpp attached", BackendConfig{Name: "k", Type: "koboldcpp", BaseURL: "x"}, true},
		{"koboldcpp owned", BackendConfig{Name: "k", Type: "koboldcpp", BaseURL: "x", Command: "kcpp"}, true},
		{"llamacpp attached", BackendConfig{Name: "l", Type: "llamacpp", BaseURL: "x"}, true},
		{"llamacpp owned", BackendConfig{Name: "l", Type: "llamacpp", BaseURL: "x", Command: "llama-server"}, true},
		{"openai remote", BackendConfig{Name: "o", Type: "openai", BaseURL: "x"}, false},
		{"openai owned", BackendConfig{Name: "o", Type: "openai", BaseURL: "x", Command: "vllm"}, true},
	}
	for _, c := range cases {
		if got := c.cfg.UsesGPU(); got != c.want {
			t.Fatalf("%s: UsesGPU = %v, want %v", c.name, got, c.want)
		}
	}
}

func TestConfigRejectsIdleUnloadOnNonKobold(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.yaml")
	if err := os.WriteFile(path, []byte(
		"listen: 127.0.0.1:4000\n"+
			"backends:\n"+
			"  - name: vllm\n"+
			"    type: openai\n"+
			"    base_url: http://127.0.0.1:8000/v1\n"+
			"    command: vllm serve\n"+
			"    idle_unload: 30m\n",
	), 0o600); err != nil {
		t.Fatalf("write config: %v", err)
	}
	if _, err := LoadConfig(path); err == nil {
		t.Fatalf("LoadConfig: expected an error for idle_unload on a non-kobold backend")
	}
}

func TestGlobalIdleUnload(t *testing.T) {
	// The top-level idle_unload fills in the per-backend idle timeouts that
	// are not set explicitly: koboldcpp gets idle_unload, a command backend
	// gets idle_stop. A per-backend value wins, and a remote backend (no
	// command) is left alone.
	dir := t.TempDir()
	path := filepath.Join(dir, "config.yaml")
	if err := os.WriteFile(path, []byte(
		"listen: 127.0.0.1:4000\n"+
			"idle_unload: 30m\n"+
			"backends:\n"+
			"  - name: kobold\n"+
			"    type: koboldcpp\n"+
			"    base_url: http://127.0.0.1:5001\n"+
			"  - name: vllm\n"+
			"    type: openai\n"+
			"    base_url: http://127.0.0.1:8000/v1\n"+
			"    command: vllm serve\n"+
			"  - name: custom\n"+
			"    type: openai\n"+
			"    base_url: http://127.0.0.1:9000/v1\n"+
			"    command: vllm serve\n"+
			"    idle_stop: 1h\n"+
			"  - name: cloud\n"+
			"    type: openai\n"+
			"    base_url: https://api.openai.com/v1\n",
	), 0o600); err != nil {
		t.Fatalf("write config: %v", err)
	}
	cfg, err := LoadConfig(path)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	byName := map[string]BackendConfig{}
	for _, b := range cfg.Backends {
		byName[b.Name] = b
	}
	// koboldcpp gets the global as idle_unload.
	if got := byName["kobold"].IdleUnload; got != 30*time.Minute {
		t.Fatalf("kobold IdleUnload = %v, want 30m", got)
	}
	// command backend gets the global as idle_stop.
	if got := byName["vllm"].IdleStop; got != 30*time.Minute {
		t.Fatalf("vllm IdleStop = %v, want 30m", got)
	}
	// per-backend idle_stop overrides the global.
	if got := byName["custom"].IdleStop; got != time.Hour {
		t.Fatalf("custom IdleStop = %v, want 1h (per-backend override)", got)
	}
	// remote openai (no command) is not a GPU backend and is unaffected.
	if got := byName["cloud"].IdleStop; got != 0 {
		t.Fatalf("cloud IdleStop = %v, want 0 (remote)", got)
	}
	if got := byName["cloud"].IdleUnload; got != 0 {
		t.Fatalf("cloud IdleUnload = %v, want 0 (remote)", got)
	}
}

func TestExtraModelsListedWhenNotRunning(t *testing.T) {
	cfg := &Config{
		Backends: []BackendConfig{
			{
				Name: "vllm", Type: "openai", BaseURL: "http://127.0.0.1:1/v1",
				Command:     "vllm serve",
				ExtraModels: []ExtraModel{{Name: "llama-70b"}},
			},
		},
		Aliases: map[string]string{"qwen": "vllm/llama-70b"},
	}
	r := NewRouter(cfg)
	// The backend isn't running, but its declared model is listed from the
	// start (seeded in the constructor).
	models := r.backends["vllm"].Models()
	if len(models) != 1 || models[0].Name != "llama-70b" {
		t.Fatalf("models = %v, want [llama-70b]", models)
	}
	// An alias to the declared model resolves.
	b, model, err := r.Resolve("qwen")
	if err != nil {
		t.Fatalf("resolve alias: %v", err)
	}
	if b.Name() != "vllm" || model != "llama-70b" {
		t.Fatalf("alias resolved %s/%s, want vllm/llama-70b", b.Name(), model)
	}
	// Bare-name resolution also finds the declared model.
	b, model, err = r.Resolve("llama-70b")
	if err != nil {
		t.Fatalf("resolve bare: %v", err)
	}
	if b.Name() != "vllm" || model != "llama-70b" {
		t.Fatalf("bare resolved %s/%s, want vllm/llama-70b", b.Name(), model)
	}
}

func TestRewriteModelToAccepted(t *testing.T) {
	// A command backend that serves its model under a name different from the
	// declared extra_model. The router rewrites the requested (declared) name
	// to the single name the backend reports.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Header().Set("Content-Type", "application/json")
			fmt.Fprint(w, `{"object":"list","data":[{"id":"real-name"}]}`)
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{
		Name: "vllm", Type: "openai", BaseURL: srv.URL + "/v1",
		ExtraModels: []ExtraModel{{Name: "declared-name"}},
	}}}
	r := NewRouter(cfg)
	b := r.backends["vllm"]

	// Declared name is not served; exactly one served model -> rewrite.
	out := r.rewriteModelToAccepted(context.Background(), b, []byte(`{"model":"declared-name"}`))
	var got map[string]any
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if got["model"] != "real-name" {
		t.Fatalf("rewrite = %v, want real-name", got["model"])
	}

	// A served name is left unchanged.
	out = r.rewriteModelToAccepted(context.Background(), b, []byte(`{"model":"real-name"}`))
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if got["model"] != "real-name" {
		t.Fatalf("served name changed to %v, want real-name", got["model"])
	}

	// Several served models and an unknown name -> no rewrite (can't guess).
	srv2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Header().Set("Content-Type", "application/json")
			fmt.Fprint(w, `{"object":"list","data":[{"id":"a"},{"id":"b"}]}`)
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv2.Close()
	r2 := NewRouter(&Config{Backends: []BackendConfig{{Name: "m", Type: "openai", BaseURL: srv2.URL + "/v1"}}})
	b2 := r2.backends["m"]
	out = r2.rewriteModelToAccepted(context.Background(), b2, []byte(`{"model":"unknown"}`))
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if got["model"] != "unknown" {
		t.Fatalf("multi-model rewrite = %v, want unknown (unchanged)", got["model"])
	}
}

func TestStreamStopsWhenClientCancels(t *testing.T) {
	// The mock backend streams one chunk, then blocks until the router closes
	// the connection (the client disconnected) — detected via its own request
	// context. It records that cancellation so the test can assert the router
	// propagated the client's cancel to the backend (so the backend can stop).
	canceled := make(chan struct{})
	var once sync.Once
	mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fl, _ := w.(http.Flusher)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fmt.Fprint(w, "data: chunk1\n\n")
		fl.Flush()
		select {
		case <-r.Context().Done():
			once.Do(func() { close(canceled) })
		case <-time.After(5 * time.Second):
		}
	}))
	defer mock.Close()

	r := NewRouter(&Config{Backends: []BackendConfig{{
		Name: "b", Type: "openai", BaseURL: mock.URL + "/v1",
	}}})
	srv := httptest.NewServer(http.HandlerFunc(r.HandleV1))
	defer srv.Close()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost,
		srv.URL+"/v1/chat/completions", strings.NewReader(`{"model":"b/m","stream":true}`))
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("client request: %v", err)
	}
	defer resp.Body.Close()

	buf := make([]byte, 1024)
	if _, err := resp.Body.Read(buf); err != nil {
		t.Fatalf("read first chunk: %v", err)
	}

	// Cancel the client (simulates the user cancelling the stream). The router
	// must close its connection to the backend, which cancels the backend's
	// request context so it can stop generating.
	cancel()
	select {
	case <-canceled:
	case <-time.After(3 * time.Second):
		t.Fatalf("backend request was not canceled after the client disconnected")
	}
}

func TestGPUIdle(t *testing.T) {
	mock := &mockKCPP{options: []string{"A.kcppt"}}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	// A remote openai backend (no command) is not a GPU backend and must not
	// affect GPUIdle.
	cfg := &Config{
		Backends: []BackendConfig{
			{Name: "kobold", Type: "koboldcpp", BaseURL: srv.URL},
			{Name: "cloud", Type: "openai", BaseURL: "http://127.0.0.1:1/v1"},
		},
	}
	r := NewRouter(cfg)
	k := r.backends["kobold"].(*KoboldCPP)
	if err := k.Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}

	// No model loaded -> the GPU is free (cloud is not a GPU backend).
	if !r.GPUIdle() {
		t.Fatalf("GPUIdle = false, want true (no model loaded)")
	}

	// A loaded model -> the GPU is busy.
	k.stateMu.Lock()
	k.state = StateReady
	k.loadedModel = "A.kcppt"
	k.stateMu.Unlock()
	if r.GPUIdle() {
		t.Fatalf("GPUIdle = true, want false (model loaded)")
	}
}

func TestFreeOtherGPU(t *testing.T) {
	// Two koboldcpp backends; A has a model loaded (active), B does not.
	// freeOtherGPU(keep=B) releases A but leaves B alone.
	mockA := &mockKCPP{options: []string{"A.kcppt"}, loaded: "A.kcppt", reloadDelay: 100 * time.Millisecond}
	srvA := httptest.NewServer(mockA.handler())
	defer srvA.Close()
	mockB := &mockKCPP{options: []string{"B.kcppt"}, reloadDelay: 100 * time.Millisecond}
	srvB := httptest.NewServer(mockB.handler())
	defer srvB.Close()

	cfg := &Config{
		Backends: []BackendConfig{
			{Name: "a", Type: "koboldcpp", BaseURL: srvA.URL},
			{Name: "b", Type: "koboldcpp", BaseURL: srvB.URL},
		},
	}
	r := NewRouter(cfg)
	r.backends["a"].Discover(context.Background())
	r.backends["b"].Discover(context.Background())

	if !r.backends["a"].GPUActive() {
		t.Fatalf("a should be active (model loaded)")
	}
	if r.backends["b"].GPUActive() {
		t.Fatalf("b should not be active")
	}

	r.freeOtherGPU(r.backends["b"])

	if r.backends["a"].GPUActive() {
		t.Fatalf("a should be released after freeOtherGPU")
	}
	if r.backends["b"].GPUActive() {
		t.Fatalf("b should be untouched")
	}
}

func TestOpenAIGPUAttachedNoOp(t *testing.T) {
	// An attached openai backend (no owned process) is excluded from GPU
	// arbitration: it reports inactive and FreeGPU is a no-op.
	o := NewOpenAIBackend(BackendConfig{Name: "x", Type: "openai", BaseURL: "http://127.0.0.1:1/v1"})
	if o.GPUActive() {
		t.Fatalf("attached openai GPUActive = true, want false")
	}
	if err := o.FreeGPU(context.Background()); err != nil {
		t.Fatalf("attached openai FreeGPU: %v", err)
	}
}

func TestJobTickDecision(t *testing.T) {
	spec, err := cron.ParseStandard("* * * * *")
	if err != nil {
		t.Fatalf("parse schedule: %v", err)
	}
	base := time.Date(2026, 11, 23, 10, 0, 0, 0, time.UTC)
	newState := func(job Job) *jobState {
		return &jobState{job: job, spec: spec, next: base, logs: newLogBuffer(1024)}
	}

	// Due + idle -> run.
	if got := newState(Job{OnBusy: "defer"}).tickOnce(base, true); got != actRun {
		t.Fatalf("due+idle: got %v, want run", got)
	}
	// Due + busy + defer (no max_wait) -> keep waiting.
	if got := newState(Job{OnBusy: "defer"}).tickOnce(base, false); got != actDefer {
		t.Fatalf("due+busy+defer: got %v, want defer", got)
	}
	// Due + busy + skip -> skip.
	if got := newState(Job{OnBusy: "skip"}).tickOnce(base, false); got != actSkip {
		t.Fatalf("due+busy+skip: got %v, want skip", got)
	}
	// Due + busy + defer past max_wait -> skip.
	js := newState(Job{OnBusy: "defer", MaxWait: time.Minute})
	js.mu.Lock()
	js.scheduledAt = base
	js.mu.Unlock()
	if got := js.tickOnce(base.Add(2*time.Minute), false); got != actSkip {
		t.Fatalf("due+busy+defer+maxwait: got %v, want skip", got)
	}
	// A not-yet-due job is left alone.
	js = &jobState{job: Job{OnBusy: "defer"}, spec: spec, next: base.Add(time.Hour), logs: newLogBuffer(1024)}
	if got := js.tickOnce(base, true); got != actNone {
		t.Fatalf("not due: got %v, want none", got)
	}
}

func TestJobAdminEndpoints(t *testing.T) {
	cfg := &Config{
		Backends: []BackendConfig{{Name: "kobold", Type: "koboldcpp", BaseURL: "http://127.0.0.1:1"}},
		Jobs: []Job{{
			Name: "train", Schedule: "0 2 * * *", Command: "echo hi", OnBusy: "defer",
		}},
	}
	r := NewRouter(cfg)

	// List.
	rec := doRequest(t, r, "GET", "/admin/jobs", "")
	if rec.Code != 200 {
		t.Fatalf("list: status %d: %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), `"name":"train"`) {
		t.Fatalf("list body: %s", rec.Body.String())
	}

	// Single job.
	rec = doRequest(t, r, "GET", "/admin/jobs/train", "")
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"schedule":"0 2 * * *"`) {
		t.Fatalf("one: status %d: %s", rec.Code, rec.Body.String())
	}

	// Logs (empty).
	rec = doRequest(t, r, "GET", "/admin/jobs/train/logs", "")
	if rec.Code != 200 {
		t.Fatalf("logs: status %d: %s", rec.Code, rec.Body.String())
	}

	// Unknown job -> 404.
	rec = doRequest(t, r, "GET", "/admin/jobs/nope", "")
	if rec.Code != 404 {
		t.Fatalf("unknown job: status %d, want 404", rec.Code)
	}
}

// --- mock llama.cpp server ---

// mockLlamaCPP emulates a llama.cpp server. In router mode it serves the
// native GET /models endpoint (every model with a status) plus the model
// load/unload API; with noNativeModels set it omits /models to emulate
// single-model mode (forcing the /v1/models fallback).
type mockLlamaCPP struct {
	mu             sync.Mutex
	models         map[string]string // name -> status
	noNativeModels bool
	loadCalls      []string
	unloadCalls    []string
	// refuseUnloadLoading makes /models/unload answer 400 "model is not
	// running" for a model whose status is "loading", like the real server.
	refuseUnloadLoading bool
	// settleAfter flips every "loading" model to "loaded" this long after the
	// first /models call (the load finishing on its own); 0 disables it.
	settleAfter time.Duration
	settleStart time.Time
	// loadDelay makes /v1/chat/completions block this long before answering
	// (the model loads inside the request) and mark the requested model
	// loaded; 0 disables it.
	loadDelay time.Duration
	// loading marks a loadDelay chat request in flight: the control API
	// answers 500 while it is set (the backend is unresponsive mid-load).
	loading bool
	// realtimeUnload emulates the real server's model API: unload answers
	// 400 "model is not running" for a model that is not running, and the
	// unload itself is asynchronous (the status stays until the model stops)
	// unless the request carries wait=1, which blocks for unloadSettle and
	// then flips the status. ignoreWait makes wait=1 behave as absent (an
	// older server); settleAfterCalls flips the status after that many unload
	// calls (0 disables it), emulating the monitor recording the exit.
	realtimeUnload   bool
	ignoreWait       bool
	unloadSettle     time.Duration
	settleAfterCalls int
	unloadAt         []time.Time
}

func (m *mockLlamaCPP) handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	mux.HandleFunc("/models", func(w http.ResponseWriter, r *http.Request) {
		if m.noNativeModels {
			http.NotFound(w, r)
			return
		}
		m.mu.Lock()
		loading := m.loading
		if m.settleAfter > 0 {
			if m.settleStart.IsZero() {
				m.settleStart = time.Now()
			} else if time.Since(m.settleStart) >= m.settleAfter {
				for name, s := range m.models {
					if s == "loading" {
						m.models[name] = "loaded"
					}
				}
			}
		}
		m.mu.Unlock()
		if loading {
			w.WriteHeader(http.StatusInternalServerError)
			json.NewEncoder(w).Encode(map[string]any{"error": "model is loading"})
			return
		}
		m.mu.Lock()
		data := make([]map[string]any, 0, len(m.models))
		for name, status := range m.models {
			data = append(data, map[string]any{
				"id":     name,
				"status": map[string]any{"value": status},
			})
		}
		m.mu.Unlock()
		json.NewEncoder(w).Encode(map[string]any{"data": data})
	})
	mux.HandleFunc("/models/load", func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			Model string `json:"model"`
		}
		json.NewDecoder(r.Body).Decode(&in)
		m.mu.Lock()
		m.loadCalls = append(m.loadCalls, in.Model)
		m.models[in.Model] = "loaded"
		m.mu.Unlock()
		json.NewEncoder(w).Encode(map[string]any{"success": true})
	})
	mux.HandleFunc("/models/unload", func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			Model string `json:"model"`
		}
		json.NewDecoder(r.Body).Decode(&in)
		m.mu.Lock()
		loading := m.loading
		status := m.models[in.Model]
		m.mu.Unlock()
		if loading {
			w.WriteHeader(http.StatusInternalServerError)
			json.NewEncoder(w).Encode(map[string]any{"error": "model is loading"})
			return
		}
		if m.realtimeUnload && status != "loaded" && status != "loading" {
			w.WriteHeader(http.StatusBadRequest)
			json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{
				"code": 400, "message": "model is not running", "type": "invalid_request_error",
			}})
			return
		}
		m.mu.Lock()
		m.unloadCalls = append(m.unloadCalls, in.Model+"?wait="+r.URL.Query().Get("wait"))
		m.unloadAt = append(m.unloadAt, time.Now())
		if m.refuseUnloadLoading && m.models[in.Model] == "loading" {
			m.mu.Unlock()
			w.WriteHeader(http.StatusBadRequest)
			json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{
				"code": 400, "message": "model is not running", "type": "invalid_request_error",
			}})
			return
		}
		async := m.realtimeUnload && (r.URL.Query().Get("wait") != "1" || m.ignoreWait)
		if !async {
			if m.realtimeUnload {
				time.Sleep(m.unloadSettle) // the model takes a moment to stop
			}
			m.models[in.Model] = "unloaded"
		} else if m.settleAfterCalls > 0 && len(m.unloadCalls) >= m.settleAfterCalls {
			m.models[in.Model] = "unloaded"
		}
		m.mu.Unlock()
		json.NewEncoder(w).Encode(map[string]any{"success": true})
	})
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, _ *http.Request) {
		m.mu.Lock()
		loading := m.loading
		m.mu.Unlock()
		if loading {
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		m.mu.Lock()
		data := make([]map[string]any, 0, len(m.models))
		for name := range m.models {
			data = append(data, map[string]any{"id": name})
		}
		m.mu.Unlock()
		json.NewEncoder(w).Encode(map[string]any{"data": data})
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model string `json:"model"`
		}
		json.NewDecoder(r.Body).Decode(&req)
		m.mu.Lock()
		delay := m.loadDelay
		if delay > 0 {
			m.models[req.Model] = "loaded"
			m.loading = true
		}
		m.mu.Unlock()
		if delay > 0 {
			time.Sleep(delay)
			m.mu.Lock()
			m.loading = false
			m.mu.Unlock()
		}
		json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{"message": map[string]any{"role": "assistant", "content": "hello from " + req.Model}}},
		})
	})
	return mux
}

func TestLlamaCPPDiscoverRouterMode(t *testing.T) {
	mock := &mockLlamaCPP{models: map[string]string{
		"ggml-org/gemma-3-4b-it-GGUF:Q4_K_M": "loaded",
		"Qwen3-8B-Q4_K_M.gguf":               "unloaded",
	}}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{Name: "llama", Type: "llamacpp", BaseURL: srv.URL}}}
	r := NewRouter(cfg)
	l := r.backends["llama"].(*LlamaCPP)
	if err := l.Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}

	// Both models are listed (loaded and unloaded), so an unloaded model can
	// be requested (the server loads it on demand).
	if got := len(l.Models()); got != 2 {
		t.Fatalf("models = %d, want 2", got)
	}
	// Per-model status is tracked from the native endpoint.
	status := l.ModelStatuses()
	if status["ggml-org/gemma-3-4b-it-GGUF:Q4_K_M"] != "loaded" {
		t.Fatalf("status[gemma] = %q, want loaded", status["ggml-org/gemma-3-4b-it-GGUF:Q4_K_M"])
	}
	if status["Qwen3-8B-Q4_K_M.gguf"] != "unloaded" {
		t.Fatalf("status[qwen] = %q, want unloaded", status["Qwen3-8B-Q4_K_M.gguf"])
	}
}

func TestLlamaCPPDiscoverFallbackToV1Models(t *testing.T) {
	// Single-model mode: no native /models endpoint, so discovery falls back
	// to the OpenAI /v1/models endpoint (no per-model status).
	mock := &mockLlamaCPP{models: map[string]string{"single-model": "loaded"}, noNativeModels: true}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{Name: "llama", Type: "llamacpp", BaseURL: srv.URL}}}
	r := NewRouter(cfg)
	l := r.backends["llama"].(*LlamaCPP)
	if err := l.Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}
	models := l.Models()
	if len(models) != 1 || models[0].Name != "single-model" {
		t.Fatalf("models = %v, want [single-model]", models)
	}
	if got := len(l.ModelStatuses()); got != 0 {
		t.Fatalf("status = %v, want empty (OpenAI fallback has no status)", l.ModelStatuses())
	}
}

func TestLlamaCPPResolveSlashName(t *testing.T) {
	mock := &mockLlamaCPP{models: map[string]string{
		"ggml-org/gemma-3-4b-it-GGUF:Q4_K_M": "loaded",
	}}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{Name: "llama", Type: "llamacpp", BaseURL: srv.URL}}}
	r := NewRouter(cfg)
	if err := r.backends["llama"].Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}

	// A bare name containing "/" is not misread as "backend/model": the
	// prefix "ggml-org" is not a backend, so it resolves as a bare name.
	b, model, err := r.Resolve("ggml-org/gemma-3-4b-it-GGUF:Q4_K_M")
	if err != nil {
		t.Fatalf("resolve bare slash name: %v", err)
	}
	if b.Name() != "llama" || model != "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M" {
		t.Fatalf("resolved %s/%s, want llama/ggml-org/...", b.Name(), model)
	}

	// The explicit "backend/model" form also works (the prefix "llama" is a
	// known backend).
	b, model, err = r.Resolve("llama/ggml-org/gemma-3-4b-it-GGUF:Q4_K_M")
	if err != nil {
		t.Fatalf("resolve backend/model: %v", err)
	}
	if b.Name() != "llama" || model != "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M" {
		t.Fatalf("resolved %s/%s, want llama/ggml-org/...", b.Name(), model)
	}
}

func TestLlamaCPPForwardSlashName(t *testing.T) {
	mock := &mockLlamaCPP{models: map[string]string{
		"ggml-org/gemma-3-4b-it-GGUF:Q4_K_M": "loaded",
	}}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{Name: "llama", Type: "llamacpp", BaseURL: srv.URL}}}
	r := NewRouter(cfg)
	if err := r.backends["llama"].Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}

	// A request carrying the slash name is routed to the llama backend and
	// forwarded with the name intact (the server routes by it).
	rec := doRequest(t, r, "POST", "/v1/chat/completions",
		`{"model":"ggml-org/gemma-3-4b-it-GGUF:Q4_K_M","messages":[{"role":"user","content":"hi"}]}`)
	if rec.Code != 200 {
		t.Fatalf("chat: status %d: %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), "hello from ggml-org/gemma-3-4b-it-GGUF:Q4_K_M") {
		t.Fatalf("chat body: %s", rec.Body.String())
	}
}

func TestLlamaCPPAdminModelManagement(t *testing.T) {
	mock := &mockLlamaCPP{models: map[string]string{
		"Qwen3-8B-Q4_K_M.gguf": "unloaded",
	}}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{Name: "llama", Type: "llamacpp", BaseURL: srv.URL}}}
	r := NewRouter(cfg)
	if err := r.backends["llama"].Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}

	// List models with per-model status.
	rec := doRequest(t, r, "GET", "/admin/backends/llama/models", "")
	if rec.Code != 200 {
		t.Fatalf("list: status %d: %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), `"Qwen3-8B-Q4_K_M.gguf"`) {
		t.Fatalf("list body missing model: %s", rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), `"unloaded"`) {
		t.Fatalf("list body missing status: %s", rec.Body.String())
	}

	// Load a model (name in the JSON body, not the URL).
	rec = doRequest(t, r, "POST", "/admin/backends/llama/models/load", `{"model":"Qwen3-8B-Q4_K_M.gguf"}`)
	if rec.Code != 200 {
		t.Fatalf("load: status %d: %s", rec.Code, rec.Body.String())
	}
	mock.mu.Lock()
	loaded := mock.models["Qwen3-8B-Q4_K_M.gguf"]
	mock.mu.Unlock()
	if loaded != "loaded" {
		t.Fatalf("model status = %q, want loaded", loaded)
	}

	// Unload a model.
	rec = doRequest(t, r, "POST", "/admin/backends/llama/models/unload", `{"model":"Qwen3-8B-Q4_K_M.gguf"}`)
	if rec.Code != 200 {
		t.Fatalf("unload: status %d: %s", rec.Code, rec.Body.String())
	}
	mock.mu.Lock()
	unloaded := mock.models["Qwen3-8B-Q4_K_M.gguf"]
	mock.mu.Unlock()
	if unloaded != "unloaded" {
		t.Fatalf("model status = %q, want unloaded", unloaded)
	}

	// Reload refreshes the list.
	rec = doRequest(t, r, "POST", "/admin/backends/llama/models/reload", "")
	if rec.Code != 200 {
		t.Fatalf("reload: status %d: %s", rec.Code, rec.Body.String())
	}
}

func TestLlamaCPPAdminModelsNonLlama(t *testing.T) {
	// The models sub-resource is llama.cpp-only; other types get a 400.
	oa := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			json.NewEncoder(w).Encode(map[string]any{"data": []map[string]any{{"id": "m1"}}})
			return
		}
		http.NotFound(w, r)
	}))
	defer oa.Close()

	cfg := &Config{Backends: []BackendConfig{{Name: "cloud", Type: "openai", BaseURL: oa.URL + "/v1"}}}
	r := NewRouter(cfg)
	rec := doRequest(t, r, "GET", "/admin/backends/cloud/models", "")
	if rec.Code != 400 {
		t.Fatalf("non-llama models: status %d, want 400", rec.Code)
	}
}

func TestLlamaCPPGPUAttachedNoOp(t *testing.T) {
	// A fresh attached llama.cpp backend (no discovery yet) reports inactive;
	// FreeGPU is a no-op when nothing is loaded.
	l := NewLlamaCPP(BackendConfig{Name: "x", Type: "llamacpp", BaseURL: "http://127.0.0.1:1"})
	if l.GPUActive() {
		t.Fatalf("attached llamacpp GPUActive = true, want false")
	}
	if err := l.FreeGPU(context.Background()); err != nil {
		t.Fatalf("attached llamacpp FreeGPU: %v", err)
	}
}

func TestLlamaCPPFreeGPUUnloadsModels(t *testing.T) {
	// idle_unload for llama.cpp: FreeGPU unloads every loaded model via the
	// server's model API (the process stays up), freeing VRAM.
	mock := &mockLlamaCPP{models: map[string]string{
		"model-a": "loaded",
		"model-b": "loaded",
		"model-c": "unloaded",
	}}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{Name: "llama", Type: "llamacpp", BaseURL: srv.URL}}}
	r := NewRouter(cfg)
	l := r.backends["llama"].(*LlamaCPP)
	if err := l.Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}

	// A loaded model -> active.
	if !l.GPUActive() {
		t.Fatalf("GPUActive = false, want true (models loaded)")
	}

	if err := l.FreeGPU(context.Background()); err != nil {
		t.Fatalf("free GPU: %v", err)
	}

	// The loaded models are unloaded (the process stays up).
	mock.mu.Lock()
	a, b := mock.models["model-a"], mock.models["model-b"]
	mock.mu.Unlock()
	if a != "unloaded" || b != "unloaded" {
		t.Fatalf("models after free: a=%q b=%q, want unloaded", a, b)
	}

	// No loaded models remain -> not active.
	if l.GPUActive() {
		t.Fatalf("GPUActive = true, want false (no models loaded)")
	}
}

func TestLlamaCPPFreeGPUWaitsForLoadingModel(t *testing.T) {
	// The incident: a model was still loading when the GPU was freed for
	// another backend. Unloading it mid-load makes the server force-kill the
	// load (400 "model is not running"), killing the in-flight request; the
	// load finishes on its own shortly after. FreeGPU must wait for the load
	// to settle, then unload it — without force-killing it.
	mock := &mockLlamaCPP{
		models:              map[string]string{"Qwen4-35B": "loading"},
		refuseUnloadLoading: true,
		settleAfter:         500 * time.Millisecond,
	}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{Name: "llama", Type: "llamacpp", BaseURL: srv.URL}}}
	r := NewRouter(cfg)
	l := r.backends["llama"].(*LlamaCPP)

	if err := l.FreeGPU(context.Background()); err != nil {
		t.Fatalf("free GPU: %v", err)
	}

	mock.mu.Lock()
	status := mock.models["Qwen4-35B"]
	unloads := len(mock.unloadCalls)
	mock.mu.Unlock()
	if status != "unloaded" {
		t.Fatalf("model status after free = %q, want unloaded", status)
	}
	if unloads != 1 {
		t.Fatalf("unload calls = %d, want exactly 1 (after the load settled)", unloads)
	}
	if l.GPUActive() {
		t.Fatalf("GPUActive = true, want false (no models loaded)")
	}
}

func TestLlamaCPPFreeGPURefreshesBeforeUnloading(t *testing.T) {
	// The tracked status can be stale (discovery is periodic): the model was
	// already gone by the time the GPU was freed. FreeGPU refreshes first, so
	// it finds nothing to unload instead of getting a 400 from the server.
	mock := &mockLlamaCPP{models: map[string]string{"Qwen4-35B": "loaded"}}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{Name: "llama", Type: "llamacpp", BaseURL: srv.URL}}}
	r := NewRouter(cfg)
	l := r.backends["llama"].(*LlamaCPP)
	if err := l.Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}
	if !l.GPUActive() {
		t.Fatalf("GPUActive = false, want true (model loaded)")
	}

	// The server drops the model behind the router's back (e.g. LRU eviction).
	mock.mu.Lock()
	mock.models["Qwen4-35B"] = "unloaded"
	mock.mu.Unlock()

	if err := l.FreeGPU(context.Background()); err != nil {
		t.Fatalf("free GPU: %v", err)
	}
	mock.mu.Lock()
	unloads := len(mock.unloadCalls)
	mock.mu.Unlock()
	if unloads != 0 {
		t.Fatalf("unload calls = %d, want 0 (the model was already gone)", unloads)
	}
	if l.GPUActive() {
		t.Fatalf("GPUActive = true, want false")
	}
}

func TestLlamaCPPFreeGPUUnloadsSynchronously(t *testing.T) {
	// The server's unload is asynchronous: the model keeps reporting "loaded"
	// until its process exits. wait=1 blocks until the model is gone, so one
	// unload per model settles the GPU instead of a re-send storm.
	mock := &mockLlamaCPP{
		models:         map[string]string{"Qwen4-35B": "loaded"},
		realtimeUnload: true,
		unloadSettle:   200 * time.Millisecond,
	}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{Name: "llama", Type: "llamacpp", BaseURL: srv.URL}}}
	r := NewRouter(cfg)
	l := r.backends["llama"].(*LlamaCPP)

	if err := l.FreeGPU(context.Background()); err != nil {
		t.Fatalf("free GPU: %v", err)
	}
	mock.mu.Lock()
	unloads := append([]string(nil), mock.unloadCalls...)
	mock.mu.Unlock()
	if len(unloads) != 1 {
		t.Fatalf("unload calls = %d (%v), want exactly 1", len(unloads), unloads)
	}
	if unloads[0] != "Qwen4-35B?wait=1" {
		t.Fatalf("unload call = %q, want Qwen4-35B?wait=1 (synchronous unload)", unloads[0])
	}
	if l.GPUActive() {
		t.Fatalf("GPUActive = true, want false (model unloaded)")
	}
}

func TestLlamaCPPFreeGPUPacesRetries(t *testing.T) {
	// An older server ignores wait=1 and unloads asynchronously: the model
	// keeps reporting "loaded" for a while. FreeGPU must re-check at a paced
	// interval, not in a tight loop hammering the server.
	mock := &mockLlamaCPP{
		models:           map[string]string{"Qwen4-35B": "loaded"},
		realtimeUnload:   true,
		ignoreWait:       true,
		settleAfterCalls: 2,
	}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{Name: "llama", Type: "llamacpp", BaseURL: srv.URL}}}
	r := NewRouter(cfg)
	l := r.backends["llama"].(*LlamaCPP)

	if err := l.FreeGPU(context.Background()); err != nil {
		t.Fatalf("free GPU: %v", err)
	}
	mock.mu.Lock()
	unloads := len(mock.unloadCalls)
	at := append([]time.Time(nil), mock.unloadAt...)
	mock.mu.Unlock()
	if unloads != 2 {
		t.Fatalf("unload calls = %d, want 2 (the model only stops after the second)", unloads)
	}
	if gap := at[1].Sub(at[0]); gap < 1800*time.Millisecond {
		t.Fatalf("re-send after %v, want >= ~2s (paced re-check, not a tight loop)", gap)
	}
	if l.GPUActive() {
		t.Fatalf("GPUActive = true, want false (model unloaded)")
	}
}

func TestRequestWaitsForOtherBackendLoading(t *testing.T) {
	// A backend that is loading a model is unresponsive: a request to another
	// backend must wait for the load to finish — then free the loading
	// backend's GPU — instead of forwarding into VRAM contention.
	mockA := &mockLlamaCPP{models: map[string]string{"qwen": "unloaded"}, loadDelay: 400 * time.Millisecond}
	srvA := httptest.NewServer(mockA.handler())
	defer srvA.Close()
	mockB := &mockLlamaCPP{models: map[string]string{"gemma": "unloaded"}}
	srvB := httptest.NewServer(mockB.handler())
	defer srvB.Close()

	cfg := &Config{
		SwapTimeout: 30 * time.Second,
		Backends: []BackendConfig{
			{Name: "a", Type: "llamacpp", BaseURL: srvA.URL},
			{Name: "b", Type: "llamacpp", BaseURL: srvB.URL},
		},
	}
	r := NewRouter(cfg)
	r.DiscoverAll(context.Background())

	done := make(chan struct{})
	go func() {
		defer close(done)
		doRequest(t, r, "POST", "/v1/chat/completions", `{"model":"qwen"}`)
	}()
	time.Sleep(50 * time.Millisecond) // let a's load window open

	start := time.Now()
	rec := doRequest(t, r, "POST", "/v1/chat/completions", `{"model":"gemma"}`)
	elapsed := time.Since(start)
	<-done

	if rec.Code != 200 {
		t.Fatalf("b request: status %d: %s", rec.Code, rec.Body.String())
	}
	if elapsed < 300*time.Millisecond {
		t.Fatalf("b was forwarded after %s, want it to wait for a's load", elapsed)
	}
	mockA.mu.Lock()
	status := mockA.models["qwen"]
	unloads := len(mockA.unloadCalls)
	mockA.mu.Unlock()
	if status != "unloaded" {
		t.Fatalf("a's model = %q after b's request, want unloaded (freed for b)", status)
	}
	if unloads == 0 {
		t.Fatalf("a's model was never unloaded")
	}
}

func TestRequestWaitsForOtherBackendLoadingTimeout(t *testing.T) {
	// The wait is bounded by swap_timeout: a backend whose load runs long
	// must not block other backends forever.
	mockA := &mockLlamaCPP{models: map[string]string{"qwen": "unloaded"}, loadDelay: 3 * time.Second}
	srvA := httptest.NewServer(mockA.handler())
	defer srvA.Close()
	mockB := &mockLlamaCPP{models: map[string]string{"gemma": "unloaded"}}
	srvB := httptest.NewServer(mockB.handler())
	defer srvB.Close()

	cfg := &Config{
		SwapTimeout: 200 * time.Millisecond,
		Backends: []BackendConfig{
			{Name: "a", Type: "llamacpp", BaseURL: srvA.URL},
			{Name: "b", Type: "llamacpp", BaseURL: srvB.URL},
		},
	}
	r := NewRouter(cfg)
	r.DiscoverAll(context.Background())

	go func() {
		doRequest(t, r, "POST", "/v1/chat/completions", `{"model":"qwen"}`)
	}()
	time.Sleep(50 * time.Millisecond)

	start := time.Now()
	rec := doRequest(t, r, "POST", "/v1/chat/completions", `{"model":"gemma"}`)
	elapsed := time.Since(start)

	if rec.Code != 200 {
		t.Fatalf("b request: status %d: %s", rec.Code, rec.Body.String())
	}
	if elapsed > time.Second {
		t.Fatalf("b waited %s, want the %s timeout to release it", elapsed, cfg.SwapTimeout)
	}
}

func TestCanceledRequestWaitingForLoadFreesNothing(t *testing.T) {
	// A client that leaves while waiting for another backend's load ends the
	// request: the wait stops and the other backend's model is left alone.
	mockA := &mockLlamaCPP{models: map[string]string{"qwen": "unloaded"}, loadDelay: 400 * time.Millisecond}
	srvA := httptest.NewServer(mockA.handler())
	defer srvA.Close()
	mockB := &mockLlamaCPP{models: map[string]string{"gemma": "unloaded"}}
	srvB := httptest.NewServer(mockB.handler())
	defer srvB.Close()

	cfg := &Config{
		SwapTimeout: 30 * time.Second,
		Backends: []BackendConfig{
			{Name: "a", Type: "llamacpp", BaseURL: srvA.URL},
			{Name: "b", Type: "llamacpp", BaseURL: srvB.URL},
		},
	}
	r := NewRouter(cfg)
	r.DiscoverAll(context.Background())

	done := make(chan struct{})
	go func() {
		defer close(done)
		doRequest(t, r, "POST", "/v1/chat/completions", `{"model":"qwen"}`)
	}()
	time.Sleep(50 * time.Millisecond) // a is loading; its window is open

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"gemma"}`))
	ctx, cancel := context.WithCancel(req.Context())
	req = req.WithContext(ctx)
	w := httptest.NewRecorder()
	go func() {
		time.Sleep(100 * time.Millisecond) // cancel while b waits for a's load
		cancel()
	}()
	start := time.Now()
	r.HandleV1(w, req)
	elapsed := time.Since(start)
	<-done

	if elapsed > 300*time.Millisecond {
		t.Fatalf("b's request took %s, want it to stop when canceled", elapsed)
	}
	mockA.mu.Lock()
	unloads := len(mockA.unloadCalls)
	mockA.mu.Unlock()
	if unloads != 0 {
		t.Fatalf("a's model unload calls = %d, want 0 (the canceled request should free nothing)", unloads)
	}
}

func TestCanceledLoadKeepsWindowUntilBackendAnswers(t *testing.T) {
	// A client that cancels mid-load leaves the backend loading with its API
	// down: the load window must outlive the request (a poller closes it once
	// the backend answers again), so a request to another backend waits for
	// the load and frees the GPU instead of contending with it.
	mockA := &mockLlamaCPP{models: map[string]string{"qwen": "unloaded"}, loadDelay: 600 * time.Millisecond}
	srvA := httptest.NewServer(mockA.handler())
	defer srvA.Close()
	mockB := &mockLlamaCPP{models: map[string]string{"gemma": "unloaded"}}
	srvB := httptest.NewServer(mockB.handler())
	defer srvB.Close()

	cfg := &Config{
		SwapTimeout: 30 * time.Second,
		Backends: []BackendConfig{
			{Name: "a", Type: "llamacpp", BaseURL: srvA.URL},
			{Name: "b", Type: "llamacpp", BaseURL: srvB.URL},
		},
	}
	r := NewRouter(cfg)
	r.DiscoverAll(context.Background())

	// a's request is canceled mid-load: its forward fails and the window is
	// handed to the poller, while a keeps loading with its API down.
	reqA := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"qwen"}`))
	ctxA, cancelA := context.WithCancel(reqA.Context())
	reqA = reqA.WithContext(ctxA)
	wA := httptest.NewRecorder()
	go func() {
		time.Sleep(100 * time.Millisecond)
		cancelA()
	}()
	go func() { r.HandleV1(wA, reqA) }()
	time.Sleep(150 * time.Millisecond) // a is still loading; the window must be open

	start := time.Now()
	recB := doRequest(t, r, "POST", "/v1/chat/completions", `{"model":"gemma"}`)
	elapsed := time.Since(start)

	if recB.Code != 200 {
		t.Fatalf("b request: status %d: %s", recB.Code, recB.Body.String())
	}
	// b waited for a's load (via the poller) instead of charging into it:
	// a's load ends ~600ms after it started, b arrived at ~150ms.
	if elapsed < 300*time.Millisecond {
		t.Fatalf("b was forwarded after %s, want it to wait for a's load", elapsed)
	}
	mockA.mu.Lock()
	status := mockA.models["qwen"]
	unloads := len(mockA.unloadCalls)
	mockA.mu.Unlock()
	if status != "unloaded" || unloads == 0 {
		t.Fatalf("a's model: status %q, unload calls %d; want unloaded", status, unloads)
	}
}

// --- shared admin load/unload (POST /admin/load, POST /admin/unload) ---

// waitLoaded polls the mock until its loaded model equals want (or the
// deadline passes). koboldcpp loads asynchronously, so the test must wait
// for the backend to catch up with the issued request.
func waitLoaded(t *testing.T, m *mockKCPP, want string) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		m.mu.Lock()
		got := m.loaded
		m.mu.Unlock()
		if got == want {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	m.mu.Lock()
	got := m.loaded
	m.mu.Unlock()
	t.Fatalf("mock loaded model = %q, want %q", got, want)
}

func TestSharedAdminLoadUnloadKoboldCPP(t *testing.T) {
	mock := &mockKCPP{options: []string{"A.kcppt", "B.kcppt"}, reloadDelay: 100 * time.Millisecond}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{
		Backends: []BackendConfig{{Name: "kobold", Type: "koboldcpp", BaseURL: srv.URL}},
		Aliases:  map[string]string{"a": "kobold/A.kcppt"},
	}
	r := NewRouter(cfg)
	if err := r.backends["kobold"].Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}

	// Load by alias: resolves to kobold/A.kcppt and is loaded through the
	// backend's admin API (reload_config).
	rec := doRequest(t, r, "POST", "/admin/load", `{"model":"a"}`)
	if rec.Code != 200 {
		t.Fatalf("load: status %d: %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), `"status":"loading"`) {
		t.Fatalf("load body: %s", rec.Body.String())
	}
	waitLoaded(t, mock, "A.kcppt")

	// Unload by model name: the admin API unloads it, the process stays up.
	rec = doRequest(t, r, "POST", "/admin/unload", `{"model":"A.kcppt"}`)
	if rec.Code != 200 {
		t.Fatalf("unload: status %d: %s", rec.Code, rec.Body.String())
	}
	mock.mu.Lock()
	loaded := mock.loaded
	mock.mu.Unlock()
	if loaded != "" {
		t.Fatalf("mock still has model loaded: %q", loaded)
	}

	// Backend-level unload with nothing loaded is a no-op success.
	rec = doRequest(t, r, "POST", "/admin/unload", `{"backend":"kobold"}`)
	if rec.Code != 200 {
		t.Fatalf("backend unload: status %d: %s", rec.Code, rec.Body.String())
	}

	// Backend-level load has no model to load -> 400.
	rec = doRequest(t, r, "POST", "/admin/load", `{"backend":"kobold"}`)
	if rec.Code != 400 {
		t.Fatalf("backend load: status %d, want 400: %s", rec.Code, rec.Body.String())
	}

	// Unknown model -> 404; empty body -> 400; wrong method -> 405.
	rec = doRequest(t, r, "POST", "/admin/load", `{"model":"nope.kcppt"}`)
	if rec.Code != 404 {
		t.Fatalf("unknown model: status %d, want 404", rec.Code)
	}
	rec = doRequest(t, r, "POST", "/admin/load", "")
	if rec.Code != 400 {
		t.Fatalf("empty body: status %d, want 400", rec.Code)
	}
	rec = doRequest(t, r, "GET", "/admin/load", "")
	if rec.Code != 405 {
		t.Fatalf("GET /admin/load: status %d, want 405", rec.Code)
	}
}

func TestSharedAdminLoadUnloadLlamaCPP(t *testing.T) {
	mock := &mockLlamaCPP{models: map[string]string{
		"Qwen3-8B-Q4_K_M.gguf": "unloaded",
		"model-b":              "loaded",
	}}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{
		Backends: []BackendConfig{{Name: "llama", Type: "llamacpp", BaseURL: srv.URL}},
		Aliases:  map[string]string{"qwen": "llama/Qwen3-8B-Q4_K_M.gguf"},
	}
	r := NewRouter(cfg)
	if err := r.backends["llama"].Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}

	// Load by alias through the server's model API.
	rec := doRequest(t, r, "POST", "/admin/load", `{"model":"qwen"}`)
	if rec.Code != 200 {
		t.Fatalf("load: status %d: %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), `"status":"loaded"`) {
		t.Fatalf("load body: %s", rec.Body.String())
	}
	mock.mu.Lock()
	st := mock.models["Qwen3-8B-Q4_K_M.gguf"]
	mock.mu.Unlock()
	if st != "loaded" {
		t.Fatalf("model status = %q, want loaded", st)
	}

	// Unload that model.
	rec = doRequest(t, r, "POST", "/admin/unload", `{"model":"qwen"}`)
	if rec.Code != 200 {
		t.Fatalf("unload: status %d: %s", rec.Code, rec.Body.String())
	}
	mock.mu.Lock()
	st = mock.models["Qwen3-8B-Q4_K_M.gguf"]
	mock.mu.Unlock()
	if st != "unloaded" {
		t.Fatalf("model status = %q, want unloaded", st)
	}

	// Backend-level unload frees every loaded model (model-b), process stays up.
	rec = doRequest(t, r, "POST", "/admin/unload", `{"backend":"llama"}`)
	if rec.Code != 200 {
		t.Fatalf("backend unload: status %d: %s", rec.Code, rec.Body.String())
	}
	mock.mu.Lock()
	b := mock.models["model-b"]
	mock.mu.Unlock()
	if b != "unloaded" {
		t.Fatalf("model-b status = %q, want unloaded", b)
	}

	// Backend-level load has no model to load -> 400.
	rec = doRequest(t, r, "POST", "/admin/load", `{"backend":"llama"}`)
	if rec.Code != 400 {
		t.Fatalf("backend load: status %d, want 400: %s", rec.Code, rec.Body.String())
	}
}

func TestSharedAdminLoadUnloadCommandBackend(t *testing.T) {
	// The health/model endpoint the spawned process is checked against. Any
	// HTTP response counts as "up", so the command itself need not serve it;
	// `sleep` stands in for a real engine (the process is the model).
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]any{"data": []map[string]any{{"id": "llama-70b"}}})
	}))
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{
		Name:        "vllm",
		Type:        "openai",
		BaseURL:     srv.URL,
		Command:     "sleep 30",
		HealthPath:  "/v1/models",
		ExtraModels: []ExtraModel{{Name: "llama-70b"}},
	}}}
	cfg.Backends[0].StartTimeout = 10 * time.Second
	r := NewRouter(cfg)
	b := r.backends["vllm"]

	// Load starts the process — for a command backend the process is the model.
	rec := doRequest(t, r, "POST", "/admin/load", `{"model":"llama-70b"}`)
	if rec.Code != 200 {
		t.Fatalf("load: status %d: %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), `"status":"started"`) {
		t.Fatalf("load body: %s", rec.Body.String())
	}
	if b.PID() == 0 {
		t.Fatalf("process not running after load")
	}

	// Unload stops the process.
	rec = doRequest(t, r, "POST", "/admin/unload", `{"model":"llama-70b"}`)
	if rec.Code != 200 {
		t.Fatalf("unload: status %d: %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), `"status":"stopped"`) {
		t.Fatalf("unload body: %s", rec.Body.String())
	}
	if b.PID() != 0 {
		t.Fatalf("process still running after unload (pid %d)", b.PID())
	}

	// Backend-level load/unload works too (no model needed: the process is it).
	rec = doRequest(t, r, "POST", "/admin/load", `{"backend":"vllm"}`)
	if rec.Code != 200 {
		t.Fatalf("backend load: status %d: %s", rec.Code, rec.Body.String())
	}
	if b.PID() == 0 {
		t.Fatalf("process not running after backend load")
	}
	rec = doRequest(t, r, "POST", "/admin/unload", `{"backend":"vllm"}`)
	if rec.Code != 200 {
		t.Fatalf("backend unload: status %d: %s", rec.Code, rec.Body.String())
	}
	if b.PID() != 0 {
		t.Fatalf("process still running after backend unload (pid %d)", b.PID())
	}
}

func TestSharedAdminLoadUnloadRemote(t *testing.T) {
	// A remote backend (no command) has nothing local to load or unload.
	oa := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			json.NewEncoder(w).Encode(map[string]any{"data": []map[string]any{{"id": "m1"}}})
			return
		}
		http.NotFound(w, r)
	}))
	defer oa.Close()

	cfg := &Config{Backends: []BackendConfig{{Name: "cloud", Type: "openai", BaseURL: oa.URL + "/v1"}}}
	r := NewRouter(cfg)
	if err := r.backends["cloud"].Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}

	rec := doRequest(t, r, "POST", "/admin/load", `{"model":"m1"}`)
	if rec.Code != 400 {
		t.Fatalf("remote load: status %d, want 400: %s", rec.Code, rec.Body.String())
	}
	rec = doRequest(t, r, "POST", "/admin/unload", `{"backend":"cloud"}`)
	if rec.Code != 400 {
		t.Fatalf("remote unload: status %d, want 400: %s", rec.Code, rec.Body.String())
	}
}

func TestSharedAdminUnloadStoppedKoboldIsFast(t *testing.T) {
	// An owned koboldcpp whose process is dead (or never started) has no
	// reachable admin API: unloading must not hang against it — its VRAM is
	// already gone with the process, so the call reports that instead.
	mock := &mockKCPP{options: []string{"A.kcppt"}, reloadDelay: 10 * time.Millisecond}
	srv := httptest.NewServer(mock.handler())
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{
		Name:        "kobold",
		Type:        "koboldcpp",
		BaseURL:     srv.URL,
		Command:     "sleep 30",
		HealthPath:  "/api/admin/list_options",
		ExtraModels: []ExtraModel{{Name: "A.kcppt"}},
	}}}
	cfg.Backends[0].StartTimeout = 10 * time.Second
	r := NewRouter(cfg)
	b := r.backends["kobold"]

	// Load starts the process and loads the model through the mock.
	rec := doRequest(t, r, "POST", "/admin/load", `{"model":"A.kcppt"}`)
	if rec.Code != 200 {
		t.Fatalf("load: status %d: %s", rec.Code, rec.Body.String())
	}
	waitLoaded(t, mock, "A.kcppt")
	// Refresh the tracked loaded model while the process is alive (the
	// periodic discovery would do this), so the unload sees a stale-but-set
	// loadedModel after the process is gone.
	if err := b.Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}

	// The process dies; its VRAM goes with it.
	b.StopProcess()

	start := time.Now()
	rec = doRequest(t, r, "POST", "/admin/unload", `{"model":"A.kcppt"}`)
	if rec.Code != 200 {
		t.Fatalf("unload: status %d: %s", rec.Code, rec.Body.String())
	}
	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Fatalf("unload of a stopped backend took %s, want a fast no-op", elapsed)
	}
	if !strings.Contains(rec.Body.String(), `"status":"stopped"`) {
		t.Fatalf("unload body: %s", rec.Body.String())
	}
}

func TestSharedAdminLoadFreesOtherGPU(t *testing.T) {
	// Loading on one GPU backend must release the other first (the same
	// arbitration the request path does), so the new model loads into a
	// free GPU instead of contending with whatever holds VRAM.
	mockA := &mockKCPP{options: []string{"A.kcppt", "B.kcppt"}, reloadDelay: 50 * time.Millisecond}
	srvA := httptest.NewServer(mockA.handler())
	defer srvA.Close()

	oai := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		json.NewEncoder(w).Encode(map[string]any{"data": []map[string]any{{"id": "llama-70b"}}})
	}))
	defer oai.Close()

	cfg := &Config{Backends: []BackendConfig{
		{Name: "kobold", Type: "koboldcpp", BaseURL: srvA.URL},
		{Name: "vllm", Type: "openai", BaseURL: oai.URL, Command: "sleep 30", HealthPath: "/v1/models", ExtraModels: []ExtraModel{{Name: "llama-70b"}}},
	}}
	cfg.Backends[1].StartTimeout = 10 * time.Second
	r := NewRouter(cfg)
	if err := r.backends["kobold"].Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}
	k := r.backends["kobold"].(*KoboldCPP)
	v := r.backends["vllm"]

	// Load A on kobold; vllm is not running yet, so there is nothing to free.
	rec := doRequest(t, r, "POST", "/admin/load", `{"model":"A.kcppt"}`)
	if rec.Code != 200 {
		t.Fatalf("load A: status %d: %s", rec.Code, rec.Body.String())
	}
	waitLoaded(t, mockA, "A.kcppt")
	// Sync the tracked state while the load is fresh (the periodic
	// discovery does this in production), so arbitration sees kobold active.
	if err := k.Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}
	if !k.GPUActive() {
		t.Fatalf("kobold should be active after loading A")
	}

	// Load on vllm: kobold's model must be released first.
	rec = doRequest(t, r, "POST", "/admin/load", `{"model":"llama-70b"}`)
	if rec.Code != 200 {
		t.Fatalf("load vllm: status %d: %s", rec.Code, rec.Body.String())
	}
	if v.PID() == 0 {
		t.Fatalf("vllm process not running after load")
	}
	mockA.mu.Lock()
	loaded := mockA.loaded
	mockA.mu.Unlock()
	if loaded != "" {
		t.Fatalf("kobold still holds %q after loading on vllm; want released", loaded)
	}

	// Load B on kobold: vllm's process must be stopped first.
	rec = doRequest(t, r, "POST", "/admin/load", `{"model":"B.kcppt"}`)
	if rec.Code != 200 {
		t.Fatalf("load B: status %d: %s", rec.Code, rec.Body.String())
	}
	waitLoaded(t, mockA, "B.kcppt")
	if v.PID() != 0 {
		t.Fatalf("vllm still running (pid %d) after loading on kobold; want stopped", v.PID())
	}
}

func TestSharedAdminUnloadAll(t *testing.T) {
	// {"all": true} frees every GPU backend in one call: koboldcpp and
	// llama.cpp unload their models, an owned command backend's process is
	// stopped, remote backends are skipped. The GPU backends are set up
	// through the mocks directly: admin load frees the other GPU backend
	// first (arbitration), so two of them cannot be loaded via the API.
	mockK := &mockKCPP{options: []string{"A.kcppt", "B.kcppt"}, reloadDelay: 10 * time.Millisecond}
	srvK := httptest.NewServer(mockK.handler())
	defer srvK.Close()
	mockK.mu.Lock()
	mockK.loaded = "A.kcppt"
	mockK.mu.Unlock()

	mockL := &mockLlamaCPP{models: map[string]string{"m1": "loaded", "m2": "unloaded"}}
	srvL := httptest.NewServer(mockL.handler())
	defer srvL.Close()

	cfg := &Config{Backends: []BackendConfig{
		{Name: "kobold", Type: "koboldcpp", BaseURL: srvK.URL},
		{Name: "llama", Type: "llamacpp", BaseURL: srvL.URL},
		// Owned command backend, never started: stopping it is a safe no-op.
		{Name: "vllm", Type: "openai", BaseURL: "http://127.0.0.1:1", Command: "sleep 30", HealthPath: "/v1/models", ExtraModels: []ExtraModel{{Name: "llama-70b"}}},
		// Remote: holds no local VRAM, must be skipped.
		{Name: "cloud", Type: "openai", BaseURL: "http://127.0.0.1:2/v1"},
	}}
	r := NewRouter(cfg)

	rec := doRequest(t, r, "POST", "/admin/unload", `{"all":true}`)
	if rec.Code != 200 {
		t.Fatalf("unload all: status %d: %s", rec.Code, rec.Body.String())
	}
	type result struct {
		Backend string `json:"backend"`
		Model   string `json:"model"`
		Status  string `json:"status"`
		State   string `json:"state"`
		Error   string `json:"error"`
	}
	var out struct {
		Backends []result `json:"backends"`
	}
	if err := json.NewDecoder(rec.Body).Decode(&out); err != nil {
		t.Fatalf("decode: %v", err)
	}
	byName := map[string]result{}
	for _, res := range out.Backends {
		byName[res.Backend] = res
	}
	if len(out.Backends) != 3 {
		t.Fatalf("backends in response = %d, want 3 (remote skipped): %s", len(out.Backends), rec.Body.String())
	}
	if byName["kobold"].Status != "unloaded" || byName["kobold"].Model != "A.kcppt" {
		t.Fatalf("kobold result: %+v", byName["kobold"])
	}
	if byName["llama"].Status != "unloaded" {
		t.Fatalf("llama result: %+v", byName["llama"])
	}
	if byName["vllm"].Status != "stopped" || byName["vllm"].State != "stopped" {
		t.Fatalf("vllm result: %+v", byName["vllm"])
	}
	if _, ok := byName["cloud"]; ok {
		t.Fatalf("remote backend must be skipped: %s", rec.Body.String())
	}

	// The backends actually released their models.
	mockK.mu.Lock()
	loadedK := mockK.loaded
	mockK.mu.Unlock()
	if loadedK != "" {
		t.Fatalf("kobold mock still loaded: %q", loadedK)
	}
	mockL.mu.Lock()
	st := mockL.models["m1"]
	mockL.mu.Unlock()
	if st != "unloaded" {
		t.Fatalf("llama mock m1 status = %q, want unloaded", st)
	}

	// Validation: "all" is unload-only and cannot name a target.
	rec = doRequest(t, r, "POST", "/admin/unload", `{"all":true,"model":"A.kcppt"}`)
	if rec.Code != 400 {
		t.Fatalf("all+model: status %d, want 400: %s", rec.Code, rec.Body.String())
	}
	rec = doRequest(t, r, "POST", "/admin/unload", `{"all":true,"backend":"kobold"}`)
	if rec.Code != 400 {
		t.Fatalf("all+backend: status %d, want 400: %s", rec.Code, rec.Body.String())
	}
	rec = doRequest(t, r, "POST", "/admin/load", `{"all":true}`)
	if rec.Code != 400 {
		t.Fatalf("load all: status %d, want 400: %s", rec.Code, rec.Body.String())
	}
	// An empty body still means "no target" -> 400, not a silent global unload.
	rec = doRequest(t, r, "POST", "/admin/unload", "")
	if rec.Code != 400 {
		t.Fatalf("empty body: status %d, want 400: %s", rec.Code, rec.Body.String())
	}
}

// --- down detection and recovery ---

func TestUnhealthyBackendRecheckedUntilItRecovers(t *testing.T) {
	// A backend that goes down (connection refused) is marked unhealthy by
	// the failed Forward, and the health loop re-discovers it every
	// health_interval until it answers again — no waiting for the next
	// refresh_interval tick, and no manual intervention.
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/models") {
			json.NewEncoder(w).Encode(map[string]any{"data": []map[string]any{{"id": "m1"}}})
			return
		}
		http.NotFound(w, r)
	})
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	addr := ln.Addr().String()
	srv := &http.Server{Handler: handler}
	go srv.Serve(ln)

	cfg := &Config{
		Backends:       []BackendConfig{{Name: "srv", Type: "openai", BaseURL: "http://" + addr}},
		HealthInterval: 20 * time.Millisecond,
	}
	r := NewRouter(cfg)
	b := r.backends["srv"]
	if err := b.Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}
	if b.State() != StateReady {
		t.Fatalf("state = %s, want ready", b.State())
	}

	// The backend goes down: the failed Forward marks it unhealthy.
	srv.Close()
	if _, err := b.Forward(context.Background(), "GET", "/models", nil, nil); err == nil {
		t.Fatalf("forward: expected an error against a closed server")
	}
	if b.State() != StateUnhealthy {
		t.Fatalf("state = %s after failed forward, want unhealthy", b.State())
	}

	// It comes back on the same address; the health loop must notice.
	ln2, err := net.Listen("tcp", addr)
	if err != nil {
		t.Fatalf("relisten: %v", err)
	}
	srv2 := &http.Server{Handler: handler}
	go srv2.Serve(ln2)
	defer srv2.Close()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go r.healthLoop(ctx)

	deadline := time.Now().Add(2 * time.Second)
	for b.State() != StateReady && time.Now().Before(deadline) {
		time.Sleep(20 * time.Millisecond)
	}
	if b.State() != StateReady {
		t.Fatalf("state = %s after recovery, want ready", b.State())
	}
	found := false
	for _, m := range b.Models() {
		if m.Name == "m1" {
			found = true
		}
	}
	if !found {
		t.Fatalf("models not refreshed after recovery: %v", b.Models())
	}
}

func TestClientCancelDoesNotMarkBackendDown(t *testing.T) {
	// A canceled request is the client leaving, not the backend failing:
	// the backend must stay ready.
	block := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			json.NewEncoder(w).Encode(map[string]any{"data": []map[string]any{{"id": "m1"}}})
			return
		}
		<-block
	}))
	defer srv.Close()
	defer close(block) // release the blocked handler before the server closes

	cfg := &Config{Backends: []BackendConfig{{Name: "srv", Type: "openai", BaseURL: srv.URL + "/v1"}}}
	r := NewRouter(cfg)
	b := r.backends["srv"]
	if err := b.Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}
	if b.State() != StateReady {
		t.Fatalf("state = %s, want ready", b.State())
	}

	cctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() {
		_, err := b.Forward(cctx, "POST", "/chat/completions", []byte(`{}`), nil)
		done <- err
	}()
	time.Sleep(50 * time.Millisecond) // let the request reach the blocked handler
	cancel()
	if err := <-done; err == nil {
		t.Fatalf("forward: expected an error after cancel")
	}
	if b.State() != StateReady {
		t.Fatalf("state = %s after client cancel, want ready (cancel is not a backend failure)", b.State())
	}
}

func TestOwnedProcessDeathMarksStopped(t *testing.T) {
	// An owned process that dies on its own is reflected at once (StateStopped
	// via the OnExit hook), and a dead process must not count as holding the
	// GPU — it keeps its PID record until Stop.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	cfg := &Config{Backends: []BackendConfig{{
		Name:         "vllm",
		Type:         "openai",
		BaseURL:      srv.URL,
		Command:      "sleep 1",
		HealthPath:   "/v1/models",
		StartTimeout: 10 * time.Second,
	}}}
	r := NewRouter(cfg)
	b := r.backends["vllm"]
	if err := b.EnsureLoaded(context.Background(), "m1"); err != nil {
		t.Fatalf("ensure loaded: %v", err)
	}
	if b.State() != StateReady {
		t.Fatalf("state = %s, want ready", b.State())
	}
	if !b.GPUActive() {
		t.Fatalf("GPUActive = false while the process is running")
	}

	// The process exits on its own; the backend must notice without a
	// discovery round-trip.
	deadline := time.Now().Add(5 * time.Second)
	for b.State() != StateStopped && time.Now().Before(deadline) {
		time.Sleep(20 * time.Millisecond)
	}
	if b.State() != StateStopped {
		t.Fatalf("state = %s after process death, want stopped", b.State())
	}
	if b.GPUActive() {
		t.Fatalf("GPUActive = true for a dead process; a dead process holds no VRAM")
	}
}

func TestHealthLoopLeavesHealthyBackendsAlone(t *testing.T) {
	// The health loop only re-checks unhealthy backends: a healthy one must
	// not be probed every tick (that is refresh_interval's job).
	var mu sync.Mutex
	probes := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		probes++
		mu.Unlock()
		json.NewEncoder(w).Encode(map[string]any{"data": []map[string]any{{"id": "m1"}}})
	}))
	defer srv.Close()

	cfg := &Config{
		Backends:       []BackendConfig{{Name: "srv", Type: "openai", BaseURL: srv.URL}},
		HealthInterval: 20 * time.Millisecond,
	}
	r := NewRouter(cfg)
	if err := r.backends["srv"].Discover(context.Background()); err != nil {
		t.Fatalf("discover: %v", err)
	}
	mu.Lock()
	before := probes
	mu.Unlock()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go r.healthLoop(ctx)
	time.Sleep(150 * time.Millisecond) // several health ticks

	mu.Lock()
	after := probes
	mu.Unlock()
	if after != before {
		t.Fatalf("health loop probed a healthy backend (%d -> %d)", before, after)
	}
}

func TestHealthIntervalDefault(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.yaml")
	if err := os.WriteFile(path, []byte("listen: 127.0.0.1:4000\n"), 0o600); err != nil {
		t.Fatalf("write config: %v", err)
	}
	cfg, err := LoadConfig(path)
	if err != nil {
		t.Fatalf("load config: %v", err)
	}
	if cfg.HealthInterval != 15*time.Second {
		t.Fatalf("default health_interval = %s, want 15s", cfg.HealthInterval)
	}

	if err := os.WriteFile(path, []byte("listen: 127.0.0.1:4000\nhealth_interval: 45s\n"), 0o600); err != nil {
		t.Fatalf("write config: %v", err)
	}
	cfg, err = LoadConfig(path)
	if err != nil {
		t.Fatalf("load config: %v", err)
	}
	if cfg.HealthInterval != 45*time.Second {
		t.Fatalf("explicit health_interval = %s, want 45s", cfg.HealthInterval)
	}
}
