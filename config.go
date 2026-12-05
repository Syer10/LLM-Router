// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

package main

import (
	"fmt"
	"net"
	"os"
	"strings"
	"time"

	"github.com/robfig/cron/v3"
	"gopkg.in/yaml.v3"
)

type Config struct {
	Listen          string            `yaml:"listen"`
	Backends        []BackendConfig   `yaml:"backends"`
	Aliases         map[string]string `yaml:"aliases"`
	// If non-empty, every /v1 and /admin request must present one of these
	// keys (Authorization: Bearer <key> or x-api-key: <key>). /health stays open.
	APIKeys         []string          `yaml:"api_keys"`
	RefreshInterval time.Duration     `yaml:"refresh_interval"` // model re-discovery period
	// HealthInterval is how often the router re-checks a backend marked
	// unhealthy (unreachable at startup, or dead while serving), so it is
	// picked up as soon as it answers again instead of waiting for the next
	// refresh_interval tick. Defaults to 15s.
	HealthInterval  time.Duration `yaml:"health_interval"`
	SwapTimeout     time.Duration     `yaml:"swap_timeout"`
	// MaxBodyBytes caps the size of a single request body (memory-exhaustion
	// DoS guard). Defaults to 100 MiB when unset.
	MaxBodyBytes int64 `yaml:"max_body_bytes"`
	// IdleUnload is the global idle timeout for freeing the local GPU. After
	// this much idle time each GPU backend releases its VRAM: a koboldcpp
	// backend unloads its model (process stays up), and a command backend
	// stops its process (idle_stop). It fills in the per-backend idle_unload /
	// idle_stop for any backend that does not set one explicitly, so a single
	// knob frees every GPU backend.
	IdleUnload time.Duration `yaml:"idle_unload"`
	// Jobs are GPU-intensive commands run on a cron schedule, only while the
	// GPU is free (no GPU backend active).
	Jobs []Job `yaml:"jobs"`
}

type BackendConfig struct {
	Name  string `yaml:"name"`
	Type  string `yaml:"type"` // "koboldcpp" | "openai" | "llamacpp"
	BaseURL string `yaml:"base_url"`

	// API key sent to the backend. For koboldcpp it also authenticates the
	// admin API (it must be the server's --password/--adminpassword when set).
	APIKey string `yaml:"api_key"`

	// If set, the router owns this backend's process: it spawns it on the
	// first request that needs it, restarts it on demand, and kills it on
	// idle_stop / shutdown. Omit to attach to an existing instance.
	Command      string   `yaml:"command"`
	WorkDir      string   `yaml:"workdir"`
	Env          []string `yaml:"env"`
	HealthPath   string   `yaml:"health_path"`
	StartTimeout time.Duration `yaml:"start_timeout"`

	// IdleUnload (koboldcpp, llamacpp): unload the loaded model(s) after this
	// much idle time, freeing VRAM while the process stays up.
	IdleUnload time.Duration `yaml:"idle_unload"`
	// IdleStop (owned): kill the process after this much idle time. For a
	// command backend this is what frees the GPU.
	IdleStop time.Duration `yaml:"idle_stop"`

	// Extra models the backend serves that discovery can't report. For a
	// command backend this declares its model name(s) so it can be routed to
	// and aliased before the process starts. For koboldcpp, `template` is a
	// .kcpps override for raw .gguf files.
	ExtraModels []ExtraModel `yaml:"extra_models"`
}

// UsesGPU reports whether the backend consumes the local GPU's VRAM. A backend
// is a GPU backend by locality: koboldcpp and llama.cpp always (local
// inference servers), and any backend the router owns via command (a local
// vLLM/Ollama/...). A remote backend (no command) does not touch the local GPU.
func (b BackendConfig) UsesGPU() bool {
	return b.Type == "koboldcpp" || b.Type == "llamacpp" || b.Command != ""
}

type ExtraModel struct {
	Name     string `yaml:"name"`
	Template string `yaml:"template"` // koboldcpp overrideconfig
}

// ExtraModelList returns the statically-declared models (extra_models) as a
// Model slice.
func (b BackendConfig) ExtraModelList() []Model {
	out := make([]Model, 0, len(b.ExtraModels))
	for _, e := range b.ExtraModels {
		out = append(out, Model{Name: e.Name, Backend: b.Name})
	}
	return out
}

func LoadConfig(path string) (*Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("reading config: %w", err)
	}
	// Expand ${VAR} and $VAR references from the environment in every
	// field (os.ExpandEnv semantics). Pass secret values like API keys via
	// environment variables, not inline in the config, since a literal $
	// in the file would be treated as a variable reference.
	data = []byte(os.Expand(string(data), os.Getenv))

	var cfg Config
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("parsing config: %w", err)
	}

	if cfg.Listen == "" {
		cfg.Listen = "127.0.0.1:4000"
	}
	if _, _, err := net.SplitHostPort(cfg.Listen); err != nil {
		return nil, fmt.Errorf("invalid listen address %q: %w", cfg.Listen, err)
	}
	if cfg.RefreshInterval == 0 {
		cfg.RefreshInterval = 5 * time.Minute
	}
	if cfg.HealthInterval <= 0 {
		cfg.HealthInterval = 15 * time.Second
	}
	if cfg.SwapTimeout == 0 {
		cfg.SwapTimeout = 15 * time.Minute
	}
	if cfg.MaxBodyBytes <= 0 {
		cfg.MaxBodyBytes = defaultMaxBodyBytes
	}

	seen := map[string]bool{}
	for i := range cfg.Backends {
		b := &cfg.Backends[i]
		if b.Name == "" {
			return nil, fmt.Errorf("backend %d: name is required", i)
		}
		if seen[b.Name] {
			return nil, fmt.Errorf("duplicate backend name %q", b.Name)
		}
		seen[b.Name] = true
		if b.Type != "koboldcpp" && b.Type != "openai" && b.Type != "llamacpp" {
			return nil, fmt.Errorf("backend %q: type must be \"koboldcpp\", \"openai\", or \"llamacpp\"", b.Name)
		}
		if b.IdleUnload > 0 && b.Type != "koboldcpp" && b.Type != "llamacpp" {
			return nil, fmt.Errorf("backend %q: idle_unload is only supported for koboldcpp and llamacpp (use idle_stop to free the GPU)", b.Name)
		}
		if b.BaseURL == "" {
			return nil, fmt.Errorf("backend %q: base_url is required", b.Name)
		}
		b.BaseURL = strings.TrimRight(b.BaseURL, "/")
		if b.Command != "" && b.StartTimeout == 0 {
			b.StartTimeout = 10 * time.Minute
		}
		if b.HealthPath == "" {
			switch b.Type {
			case "koboldcpp":
				// Works even when no model is loaded.
				b.HealthPath = "/api/admin/list_options"
			case "llamacpp":
				// Lightest liveness check; works before any model loads.
				b.HealthPath = "/health"
			default:
				b.HealthPath = "/v1/models"
			}
		}
	}

	// The global idle_unload fills in the per-backend idle timeouts that are
	// not set explicitly: a koboldcpp or llamacpp backend gets idle_unload
	// (unload the model(s), process stays up), and a command backend gets
	// idle_stop (stop the process, which is what frees its GPU). A per-backend
	// value always wins over the global.
	if cfg.IdleUnload > 0 {
		for i := range cfg.Backends {
			b := &cfg.Backends[i]
			if (b.Type == "koboldcpp" || b.Type == "llamacpp") && b.IdleUnload == 0 {
				b.IdleUnload = cfg.IdleUnload
			}
			if b.Command != "" && b.IdleStop == 0 {
				b.IdleStop = cfg.IdleUnload
			}
		}
	}

	seenJobs := map[string]bool{}
	for i := range cfg.Jobs {
		j := &cfg.Jobs[i]
		if j.Name == "" {
			return nil, fmt.Errorf("job %d: name is required", i)
		}
		if seenJobs[j.Name] {
			return nil, fmt.Errorf("duplicate job name %q", j.Name)
		}
		seenJobs[j.Name] = true
		if j.Command == "" {
			return nil, fmt.Errorf("job %q: command is required", j.Name)
		}
		if _, err := cron.ParseStandard(j.Schedule); err != nil {
			return nil, fmt.Errorf("job %q: invalid schedule %q", j.Name, j.Schedule)
		}
		if j.OnBusy != "" && j.OnBusy != "defer" && j.OnBusy != "skip" {
			return nil, fmt.Errorf("job %q: on_busy must be \"defer\" or \"skip\"", j.Name)
		}
	}
	return &cfg, nil
}
