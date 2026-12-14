// Package bergamot translates text with local Bergamot models using Go and
// native SIMD assembly. It works with CGO_ENABLED=0.
package bergamot

import "github.com/AvrovaDonz2026/bergamot-go/internal/engine"

// Config controls model loading and translation. The zero value uses ./model_data,
// automatic CPU detection, greedy decoding and lexical shortlists when available.
type Config struct {
	ModelsDir    string // Root containing language-pair directories.
	AutoDownload bool   // Download missing models on first use.
	BackendName  string // Empty or "auto" selects the CPU backend.
	BeamSize     int    // Values greater than one enable beam search.
	Workers      int    // Zero uses the number of available CPUs.
	BatchSize    int    // Zero uses four sentences per batch, one disables batching.
	NoShortlist  bool   // Use the full target vocabulary.
}

// Result contains the translated text, model route, sentence and token counts,
// and inference latency.
type Result = engine.Result

// Engine caches loaded models and supports concurrent translation calls.
type Engine struct {
	inner *engine.Engine
}

// New starts the worker pool. Models are loaded lazily on the first translation
// for each language pair. Call Close when all translations have finished.
func New(cfg Config) (*Engine, error) {
	if cfg.ModelsDir == "" {
		cfg.ModelsDir = "./model_data"
	}
	e, err := engine.New(engine.Config{
		ModelsDir:    cfg.ModelsDir,
		AutoDownload: cfg.AutoDownload,
		BackendName:  cfg.BackendName,
		BeamSize:     cfg.BeamSize,
		Workers:      cfg.Workers,
		BatchSize:    cfg.BatchSize,
		UseShortlist: !cfg.NoShortlist,
	})
	if err != nil {
		return nil, err
	}
	return &Engine{inner: e}, nil
}

// Translate translates text from one language to another, routing through
// English when a direct model is unavailable.
func (e *Engine) Translate(from, to, text string) (*Result, error) {
	return e.inner.Translate(from, to, text)
}

// TranslateBatch translates texts for the same language pair in input order.
func (e *Engine) TranslateBatch(from, to string, texts []string) ([]*Result, error) {
	return e.inner.TranslateBatch(from, to, texts)
}

// BackendName reports the selected CPU backend.
func (e *Engine) BackendName() string {
	return e.inner.Backend().Name()
}

// Close stops the worker pool. It is safe to call more than once.
func (e *Engine) Close() {
	e.inner.Close()
}
