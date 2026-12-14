package shortlist

import (
	"slices"
	"testing"

	"github.com/AvrovaDonz2026/bergamot-go/internal/testmodel"
)

func TestLoadAndFilterRealShortlist(t *testing.T) {
	testShortlistPath := testmodel.Path(t, "ende/lex.50.50.ende.s2t.bin")
	sl, err := Load(testShortlistPath)
	if err != nil {
		t.Fatalf("Load(%q) failed: %v", testShortlistPath, err)
	}

	if sl.FirstNum != 50 {
		t.Errorf("FirstNum = %d, want 50", sl.FirstNum)
	}
	if sl.BestNum != 50 {
		t.Errorf("BestNum = %d, want 50", sl.BestNum)
	}
	if got := len(sl.wordToOffset); got != 32001 {
		t.Errorf("len(wordToOffset) = %d, want 32001", got)
	}
	if got := len(sl.offsetToWordIds); got != 1022904 {
		t.Errorf("len(offsetToWordIds) = %d, want 1022904", got)
	}

	// Empty input should return [0..49]
	emptyOut := sl.Filter(nil)
	if len(emptyOut) != 50 {
		t.Fatalf("Filter(nil) len = %d, want 50", len(emptyOut))
	}
	for i := 0; i < 50; i++ {
		if emptyOut[i] != int32(i) {
			t.Fatalf("Filter(nil)[%d] = %d, want %d", i, emptyOut[i], i)
		}
	}

	// Filter with typical source tokens + out-of-range/negative tokens
	src := []int32{0, 265, 500, 1000, 5000, -1, 999999}
	filtered := sl.Filter(src)
	if len(filtered) <= 50 {
		t.Errorf("Filter(%v) len = %d, expected > 50", src, len(filtered))
	}
	if !slices.IsSorted(filtered) {
		t.Errorf("Filter output is not sorted")
	}
	for i := 1; i < len(filtered); i++ {
		if filtered[i] == filtered[i-1] {
			t.Fatalf("Filter output contains duplicate token ID %d", filtered[i])
		}
	}
	for i := 0; i < 50; i++ {
		if filtered[i] != int32(i) {
			t.Fatalf("Filter output missing firstNum token %d (got %d)", i, filtered[i])
		}
	}

	t.Logf("Loaded shortlist: magic=(0x%x, 0x%x) firstNum=%d bestNum=%d w2o=%d o2w=%d filteredLen=%d",
		sl.Magic0, sl.Magic1, sl.FirstNum, sl.BestNum, len(sl.wordToOffset), len(sl.offsetToWordIds), len(filtered))
}
