package schema

import (
	"errors"
	"reflect"
	"runtime"
	"strings"
	"testing"
)

// scanned is every value Scan showed, as path and first token.
func scanned(text string) ([]string, error) {
	var seen []string
	err := Scan([]byte(text), func(path []Step, first []byte) error {
		seen = append(seen, pathString(path)+" "+string(first))
		return nil
	})
	return seen, err
}

func TestScanRefusesOnlyWhatIsNotOneValueOrHasAMemberTwice(t *testing.T) {
	arrays := func(n int) string { return strings.Repeat("[", n) + strings.Repeat("]", n) }
	// Each of these Decode refuses for its number or its depth.
	for name, text := range map[string]string{
		"a number above the range":        `{"a":1e401}`,
		"a number below the range":        `[1e-401]`,
		"a number of 401 digits":          strings.Repeat("9", 401),
		"513 arrays":                      arrays(513),
		"2000 objects":                    strings.Repeat(`{"a":`, 2000) + "1" + strings.Repeat("}", 2000),
		"a number out of range, 600 deep": strings.Repeat("[", 600) + "1e999" + strings.Repeat("]", 600),
		"10000 arrays":                    arrays(10000),
	} {
		if _, err := Decode([]byte(text)); err == nil {
			t.Errorf("%s: Decode accepted it, so the case shows nothing", name)
		}
		if _, err := scanned(text); err != nil {
			t.Errorf("%s: Scan: %.100v", name, err)
		}
	}
	refused := map[string]string{
		`{"a":1,"a":2}`:                                         "$.a: duplicate member",
		`{"a":1e401,"b":[{"c":1,"c":2}]}`:                       "$.b[0].c: duplicate member",
		arrays(600)[:600] + `{"k":0,"k":0}` + arrays(600)[600:]: "$" + strings.Repeat("[0]", 600) + ".k: duplicate member",
		// One name, spelled in two ways.
		`{"café":1,"café":2}`:       `$["café"]: duplicate member`,
		`{"a\/b":1,"x":{},"a/b":2}`: `$["a/b"]: duplicate member`,
		// Bytes that are not UTF-8 are read as U+FFFD, whichever bytes they were.
		"{\"\xff\":1,\"\xfe\":2}": "$[\"�\"]: duplicate member",
		// The ninth name and the eleventh are found as the first eight are.
		`{"a":0,"b":0,"c":0,"d":0,"e":0,"f":0,"g":0,"h":0,"a":0}`:             "$.a: duplicate member",
		`{"a":0,"b":0,"c":0,"d":0,"e":0,"f":0,"g":0,"h":0,"i":0,"a":0}`:       "$.a: duplicate member",
		`{"a":0,"b":0,"c":0,"d":0,"e":0,"f":0,"g":0,"h":0,"i":0,"j":0,"i":0}`: "$.i: duplicate member",
	}
	for text, want := range refused {
		_, err := scanned(text)
		if _, duplicate := errors.AsType[*DuplicateError](err); !duplicate || err.Error() != want {
			t.Errorf("Scan(%.40s): err = %.80v, want %.80q", text, err, want)
		}
		// Decode, which reads with the same scanner, says the same of what is within its limits.
		if _, decodeErr := Decode([]byte(text)); !strings.Contains(text, "1e401") && !strings.HasPrefix(text, "[[") && (decodeErr == nil || decodeErr.Error() != want) {
			t.Errorf("Decode(%.40s): err = %.80v, want %.80q", text, decodeErr, want)
		}
	}
	// The same name in two objects is no duplicate, nor are names that differ in case or by a space.
	for _, text := range []string{
		`[{"a":1},{"a":2}]`,
		`{"a":{"a":{"a":1}}}`,
		`{"a":1,"A":2,"a ":3,"":4}`,
		`{"a":0,"b":0,"c":0,"d":0,"e":0,"f":0,"g":0,"h":0,"i":0,"j":0}`,
	} {
		if _, err := scanned(text); err != nil {
			t.Errorf("Scan(%s): %v", text, err)
		}
	}
	for _, text := range []string{``, ` `, `{"a":1} {"a":2}`, `{"a":1}]`, `nul`, `{"a":1,}`, `[1 2]`, `{"a" 1}`, `"a`, arrays(10001)} {
		if _, err := scanned(text); err == nil {
			t.Errorf("Scan(%.20q) accepted the text", text)
		}
	}
}

func TestScanShowsEveryValueOnceWithItsPath(t *testing.T) {
	got, err := scanned(" { \"a\" : [ 1e401 , \"x, ]\\\"}\" , null ] ,\n\"first name\":{\"b\":true,\"c\":[]},\"d\":-0.5}\t")
	want := []string{
		`$ {`,
		`$.a [`,
		`$.a[0] 1e401`,
		`$.a[1] "x, ]\"}"`,
		`$.a[2] null`,
		`$["first name"] {`,
		`$["first name"].b true`,
		`$["first name"].c [`,
		`$.d -0.5`,
	}
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Errorf("Scan showed %q, %v; want %q", got, err, want)
	}
	for _, text := range []string{`7`, ` "a" `, `null`} {
		if got, err := scanned(text); err != nil || !reflect.DeepEqual(got, []string{"$ " + strings.TrimSpace(text)}) {
			t.Errorf("Scan(%q) showed %q, %v", text, got, err)
		}
	}
	// The visit's error ends the scan and is the scan's error.
	stop, visits := errors.New("enough"), 0
	err = Scan([]byte(`[1,2,3]`), func([]Step, []byte) error {
		if visits++; visits == 3 {
			return stop
		}
		return nil
	})
	if err != stop || visits != 3 {
		t.Errorf("Scan = %v after %d visits, want the visit's error after 3", err, visits)
	}
}

func TestScanBuildsNothing(t *testing.T) {
	// A million small objects in 8 MiB: as maps they are hundreds of MiB.
	const objects = 1 << 20
	text := []byte(`{"list":[` + strings.Repeat(`{"a":1},`, objects-1) + `{"a":1}]}`)
	values := 0
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	err := Scan(text, func([]Step, []byte) error {
		values++
		return nil
	})
	runtime.ReadMemStats(&after)
	// The root, the list, and an object and a number for each element.
	if want := 2 + 2*objects; err != nil || values != want {
		t.Fatalf("Scan = %v after %d values, want %d", err, values, want)
	}
	if allocated := after.TotalAlloc - before.TotalAlloc; allocated > 1<<20 {
		t.Errorf("Scan allocated %d KiB for %d MiB of text, want under 1 MiB", allocated>>10, len(text)>>20)
	}
}
