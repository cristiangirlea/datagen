package qa

import (
	"strings"
	"testing"
	"unicode/utf8"
)

func TestPassage(t *testing.T) {
	cases := []struct {
		name     string
		document string
		quote    string
		want     string
		ok       bool
	}{
		{"a passage as it is", "The lamp is lit before sunset.", "lamp is lit", "lamp is lit", true},
		{"the whole document", "The lamp is lit before sunset.", "The lamp is lit before sunset.", "The lamp is lit before sunset.", true},
		{"white space as it is", "The lamp is lit.", " ", " ", true},

		{"a run of white space in the document", "It is lit  before\n\tsunset, always.", "lit before sunset", "lit  before\n\tsunset", true},
		{"a run of white space in the quote", "It is lit before sunset, always.", "lit \n before\t\tsunset", "lit before sunset", true},
		{"a no-break space", "It opens at nine\u00a0sharp.", "at nine sharp", "at nine\u00a0sharp", true},
		{"a line end of two bytes", "It is lit before\r\nsunset.\r\n", "lit before sunset.", "lit before\r\nsunset.", true},
		{"a line end of two bytes against one", "It is lit before\r\nsunset.\r\n", "lit before\nsunset", "lit before\r\nsunset", true},
		{"white space around the quote", "The lamp is lit  before sunset.", " \n lamp is lit before\t", "lamp is lit  before", true},
		{"white space around the quote only", "The lamp is lit before sunset.", "\tlamp is lit\n", "lamp is lit", true},
		{"a dash and a mark of another kind each", "From dusk \u2014 they say \u201calways\u201d \u2014 to dawn.", "dusk \u2013 they say \u201ealways\u201f \u2212 to", "dusk \u2014 they say \u201calways\u201d \u2014 to", true},

		{"the first of two passages that read the same", "They ring  twice, then ring   twice.", "ring twice", "ring  twice", true},
		{"the first of two passages, whatever their spacing", "Go up  north, or up\nnorth.", "up north", "up  north", true},
		{"a passage as it is, after one that only reads the same", "Go up  north, or up north.", "up north", "up north", true},

		{"runes of several bytes before, in and after", "Żółw — «wolny»  idzie do łąki… już", "«wolny» idzie do łąki…", "«wolny»  idzie do łąki…", true},
		{"a passage from a mark to a mark", "é\u201cring  twice\u201dé", `"ring twice"`, "\u201cring  twice\u201d", true},
		{"a passage that ends the document", "naïve  café", "naïve café", "naïve  café", true},

		{"other capitals", "The lamp is lit  before sunset.", "the lamp is lit before", "", false},
		{"marks of Markdown", "Never touch  **the** wick.", "touch the wick", "", false},
		{"marks of Markdown in the quote", "Never touch  the wick.", "touch **the** wick", "", false},
		{"three dots for the one character", "Out  by dawn… then lit.", "by dawn... then", "", false},
		{"the one character for three dots", "Out  by dawn... then lit.", "by dawn… then", "", false},
		{"a quote that was made up", "The lamp is lit  before sunset.", "The lamp is lit at noon.", "", false},
		{"two passages joined", "The lamp is lit.  It burns.  It is out by dawn.", "The lamp is lit. It is out by dawn.", "", false},
		{"white space the document does not have", "litbefore sunset", "lit before sunset", "", false},
		{"white space the quote does not have", "lit  before sunset", "litbefore sunset", "", false},
		{"a dash for white space", "dusk  to dawn", "dusk-to dawn", "", false},
		{"a soft hyphen", "dusk\u00adto  dawn", "dusk-to dawn", "", false},
		{"a wide hyphen", "dusk\uff0dto  dawn", "dusk-to dawn", "", false},
		{"a grave accent for a mark", "the keeper`s  lamp", "the keeper's lamp", "", false},
		{"angle marks", "the «old»  lamp", `the "old" lamp`, "", false},
		{"a triple prime", "the\u2034 old  lamp", `the" old lamp`, "", false},
		{"only white space, not as the document has it", "The lamp is lit.", " \n", "", false},
		{"only white space, in a document without any", "Lamp", "\t", "", false},
		{"an empty quote", "The lamp is lit.", "", "", false},
		{"an empty document", "", "lamp", "", false},
		{"nothing at all", "", "", "", false},

		// Not text the tool is given: it must still get whole runes, or nothing.
		{"a document that is not UTF-8", "lit\xff  before\xe2\x80", "lit before", "", false},
		{"a passage beside a byte that is not UTF-8", "\xfflit  before\xe2\x80", "lit before", "lit  before", true},
		{"a quote that is not UTF-8", "lit\xff  before", "lit\xff before", "", false},
		{"the second byte of a rune", "caf\u00e9  noir", "\xa9 noir", "", false},
		{"the second byte of a rune, as it is", "caf\u00e9", "\xa9", "", false},
	}
	for _, tc := range cases {
		got, ok := Passage(tc.document, tc.quote)
		if got != tc.want || ok != tc.ok {
			t.Errorf("%s: Passage(%q, %q) = %q, %v; want %q, %v", tc.name, tc.document, tc.quote, got, ok, tc.want, tc.ok)
		}
		if ok && !strings.Contains(tc.document, got) {
			t.Errorf("%s: %q is not in the document", tc.name, got)
		}
	}
}

func TestPassageEqualities(t *testing.T) {
	groups := []struct {
		ascii string
		marks []rune
	}{
		{"-", []rune{0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212}},
		{"'", []rune{0x2018, 0x2019, 0x201A, 0x201B, 0x2032}},
		{`"`, []rune{0x201C, 0x201D, 0x201E, 0x201F, 0x2033}},
	}
	for _, group := range groups {
		for _, mark := range group.marks {
			// Two spaces in the document: no quote below is in it as it is.
			typographic, plain := "the keeper"+string(mark)+"s  lamp", "the keeper"+group.ascii+"s lamp"
			if got, ok := Passage("See "+typographic+".", plain); !ok || got != typographic {
				t.Errorf("U+%04X in the document, %q in the quote: %q, %v", mark, group.ascii, got, ok)
			}
			if got, ok := Passage("See the keeper"+group.ascii+"s  lamp.", "the keeper"+string(mark)+"s lamp"); !ok || got != "the keeper"+group.ascii+"s  lamp" {
				t.Errorf("%q in the document, U+%04X in the quote: %q, %v", group.ascii, mark, got, ok)
			}
			// A mark of one group is never one of another.
			for _, other := range groups {
				if other.ascii == group.ascii {
					continue
				}
				if got, ok := Passage("See "+typographic+".", "the keeper"+other.ascii+"s lamp"); ok {
					t.Errorf("U+%04X in the document, %q in the quote: found %q", mark, other.ascii, got)
				}
			}
		}
	}
}

func TestPassageInALargeDocumentThatNearlyMatchesEverywhere(t *testing.T) {
	// A mebibyte in which the quote begins at every fourth byte and ends only at the last.
	document := strings.Repeat("ab  ", 1<<18) + "c"
	quote := strings.Repeat("ab ", 1000) + "c"
	want := document[len(document)-len("ab  ")*1000-1:]
	if got, ok := Passage(document, quote); !ok || got != want {
		t.Errorf("the passage at the end: %d bytes, %v; want %d bytes", len(got), ok, len(want))
	}
	if got, ok := Passage(document, strings.Repeat("ab ", 1000)+"d"); ok {
		t.Errorf("a quote that ends otherwise: found %d bytes", len(got))
	}
}

func TestPassageInALargeDocumentKeepsLittleBesideIt(t *testing.T) {
	document := strings.Repeat("The lamp  is lit. ", 1<<16) + "It is out  by dawn."
	result := testing.Benchmark(func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, ok := Passage(document, "out by dawn."); !ok {
				b.Fatal("not found")
			}
		}
	})
	// The document in its other spelling and no more: not an offset for each of its bytes.
	if got, most := result.AllocedBytesPerOp(), int64(2*len(document)); got > most {
		t.Errorf("%d bytes allocated for a document of %d, want at most %d", got, len(document), most)
	}
}

func FuzzPassage(f *testing.F) {
	f.Add("The lamp is lit  before sunset.", "lit before sunset")
	f.Add("From dusk \u2014 they say \u201calways\u201d \u2014 to dawn.", `dusk - they say "always" - to`)
	f.Add("It is lit before\r\nsunset.\r\n", " lit before sunset. ")
	f.Add("caf\u00e9  noir", "\xa9 noir")
	f.Add("caf\u00e9", "\xa9")
	f.Add("lit\xff  before\xe2\x80", "\x80 lit\xff before")
	f.Add("", " ")
	f.Fuzz(func(t *testing.T, document, quote string) {
		passage, ok := Passage(document, quote)
		if !ok {
			if passage != "" {
				t.Fatalf("no passage, and yet %q", passage)
			}
			return
		}
		if passage == "" || !strings.Contains(document, passage) {
			t.Fatalf("Passage(%q, %q) = %q, which is not a passage of the document", document, quote, passage)
		}
		if strings.Contains(document, quote) && passage != quote {
			t.Fatalf("Passage(%q, %q) = %q: the quote is in the document as it is", document, quote, passage)
		}
		if utf8.ValidString(document) && !utf8.ValidString(passage) {
			t.Fatalf("Passage(%q, %q) = %q: a rune of the document is cut", document, quote, passage)
		}
		// What is stored is found again byte for byte: the judge pass reads it so.
		if again, ok := Passage(document, passage); !ok || again != passage {
			t.Fatalf("Passage(%q, %q) = %q, %v: the passage is not found as it is", document, passage, again, ok)
		}
	})
}
