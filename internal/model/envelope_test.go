package model

import (
	"context"
	"runtime"
	"strings"
	"testing"
)

// crowded is a completion of exactly size bytes whose unused member holds one small object for every eight of them; last is the final one.
func crowded(t *testing.T, size int, last string) (body []byte, objects int) {
	t.Helper()
	const head, tail = `{"usage":{"details":[`, `]},"choices":[{"message":{"content":"{\"a\":1}"},"finish_reason":"stop"}]}`
	const small = `{"a":1},`
	objects = (size - len(head) - len(last) - len(tail)) / len(small)
	pad := size - len(head) - objects*len(small) - len(last) - len(tail)
	body = []byte(head + strings.Repeat(small, objects) + last + strings.Repeat(" ", pad) + tail)
	if len(body) != size {
		t.Fatalf("the response is %d bytes, want %d", len(body), size)
	}
	return body, objects + 1
}

func TestLargeEnvelopeIsReadWithoutBuildingWhatIsNotUsed(t *testing.T) {
	// The size limit of a response.
	body, objects := crowded(t, 8<<20, `{"a":1}`)
	if objects < 1_000_000 {
		t.Fatalf("the response holds %d small objects, want a million", objects)
	}
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	reply, err := readEnvelope(body)
	runtime.ReadMemStats(&after)
	if err != nil || reply != (Reply{Content: `{"a":1}`, FinishReason: "stop"}) {
		t.Fatalf("reply = %+v, err = %v; want the completion read", reply, err)
	}
	// Measured: 18 allocations, under 2 KiB. As maps and slices the million objects take hundreds of MiB.
	if allocated := after.TotalAlloc - before.TotalAlloc; allocated > 1<<20 {
		t.Errorf("reading the envelope allocated %d KiB, want under 1 MiB", allocated>>10)
	}

	// A member twice in the last of the million objects is still found, and through the client it is the same error as ever.
	// 8388608 bytes less the 21, 13 and 74 around the small objects hold 1048562 of them: the last object has that index.
	body, _ = crowded(t, 8<<20, `{"a":1,"a":2}`)
	want := "response: $.usage.details[1048562].a: duplicate member"
	if _, err := readEnvelope(body); err == nil || err.Error() != want {
		t.Errorf("err = %v, want %q", err, want)
	}
	srv, count := serve(t, func(int) (int, string) { return 200, string(body) })
	_, err = testClient().Complete(context.Background(), srv.URL, nil)
	if want := "POST " + srv.URL + "/chat/completions: " + want; err == nil || err.Error() != want {
		t.Errorf("Complete: err = %v, want %q", err, want)
	}
	if count.Load() != 1 {
		t.Errorf("%d requests, want 1", count.Load())
	}
}

func TestEnvelopeKeepsOnlyTheFirstChoicesContent(t *testing.T) {
	// 2 MiB of content in the first choice, and as much in a later choice and in an unused member.
	big := strings.Repeat("a", 2<<20)
	body := []byte(`{"note":"` + big + `","choices":[{"message":{"content":"` + big + `","reasoning_content":"` + big + `"},"finish_reason":"stop"},{"message":{"content":"` + big + `"},"finish_reason":"length"}]}`)
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	reply, err := readEnvelope(body)
	runtime.ReadMemStats(&after)
	if err != nil || reply.Content != big || reply.FinishReason != "stop" {
		t.Fatalf("reply of %d bytes, finish reason %q, err = %v", len(reply.Content), reply.FinishReason, err)
	}
	// One copy of the content, and nothing of the three other strings: four copies would be 8 MiB.
	if allocated := after.TotalAlloc - before.TotalAlloc; allocated > 3<<20 {
		t.Errorf("reading the envelope allocated %d KiB, want under 3 MiB", allocated>>10)
	}
}

func TestEnvelopeNestingIsFollowedAsDeepAsADecoderGoes(t *testing.T) {
	const choices = `"choices":[{"message":{"content":"x"},"finish_reason":"stop"}]`
	nested := func(n int) []byte {
		return []byte(`{"timings":` + strings.Repeat("[", n) + strings.Repeat("]", n) + `,` + choices + `}`)
	}
	// With the object around them: 10000 levels, which a decoder reads, and one more, which it refuses.
	if reply, err := readEnvelope(nested(9999)); err != nil || reply != (Reply{Content: "x", FinishReason: "stop"}) {
		t.Errorf("10000 levels: reply = %+v, err = %v", reply, err)
	}
	if _, err := readEnvelope(nested(10000)); err != errNotACompletion {
		t.Errorf("10001 levels: err = %v, want %v", err, errNotACompletion)
	}
	// Far deeper than any stack should follow.
	if _, err := readEnvelope([]byte(strings.Repeat("[", 4<<20))); err != errNotACompletion {
		t.Errorf("4 MiB of open brackets: err = %v, want %v", err, errNotACompletion)
	}
}
