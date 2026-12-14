// Package main exports the translation engine as a C shared or static library.
package main

/*
#include <stdint.h>
#include <stdlib.h>
typedef const char *bergamot_string;
*/
import "C"

import (
	"os"
	"sync"
	"unsafe"

	"github.com/AvrovaDonz2026/bergamot-go/internal/engine"
)

// Only integer handles cross the ABI. Close removes the handle before waiting
// for existing calls, so it cannot interrupt a worker or block other engines.
type instance struct {
	engine *engine.Engine
	active sync.WaitGroup
}

var (
	mu      sync.Mutex
	nextID  C.uint64_t
	engines = make(map[C.uint64_t]*instance)
)

func setError(out **C.char, message string) {
	if out != nil {
		*out = C.CString(message)
	}
}

//export bergamot_open
func bergamot_open(modelsDir C.bergamot_string, workers C.int, errOut **C.char) C.uint64_t {
	if errOut != nil {
		*errOut = nil
	}
	dir := C.GoString(modelsDir)
	info, err := os.Stat(dir)
	if err != nil {
		setError(errOut, err.Error())
		return 0
	}
	if !info.IsDir() {
		setError(errOut, "expected a model directory")
		return 0
	}
	e, err := engine.New(engine.Config{ModelsDir: dir, Workers: int(workers), UseShortlist: true})
	if err != nil {
		setError(errOut, err.Error())
		return 0
	}
	mu.Lock()
	defer mu.Unlock()
	nextID++
	engines[nextID] = &instance{engine: e}
	return nextID
}

//export bergamot_translate
func bergamot_translate(id C.uint64_t, src, dst, text C.bergamot_string, errOut **C.char) *C.char {
	if errOut != nil {
		*errOut = nil
	}
	mu.Lock()
	inst := engines[id]
	if inst != nil {
		inst.active.Add(1)
	}
	mu.Unlock()
	if inst == nil {
		setError(errOut, "invalid or closed engine handle")
		return nil
	}
	defer inst.active.Done()
	if src == nil || dst == nil || text == nil {
		setError(errOut, "source, target and text are required")
		return nil
	}
	res, err := inst.engine.Translate(C.GoString(src), C.GoString(dst), C.GoString(text))
	if err != nil {
		setError(errOut, err.Error())
		return nil
	}
	return C.CString(res.Text)
}

//export bergamot_close
func bergamot_close(id C.uint64_t) {
	mu.Lock()
	inst := engines[id]
	delete(engines, id)
	mu.Unlock()
	if inst != nil {
		inst.active.Wait()
		inst.engine.Close()
	}
}

//export bergamot_free
func bergamot_free(s *C.char) {
	C.free(unsafe.Pointer(s))
}

func main() {}
