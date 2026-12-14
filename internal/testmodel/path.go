// Package testmodel locates the real translation fixtures used by integration tests.
package testmodel

import (
	"os"
	"path/filepath"
	"testing"
)

// Path resolves a fixture relative to model_data from an internal package test.
func Path(t testing.TB, name string) string {
	t.Helper()
	if testing.Short() {
		t.Skip("requires translation models")
	}
	dir := os.Getenv("BERGAMOT_TEST_MODELS")
	if dir == "" {
		dir = "../../model_data"
	}
	return filepath.Join(dir, name)
}
