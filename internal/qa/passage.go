package qa

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

// Passage finds a quote in its document: the quote itself when it is there byte for byte, otherwise the first passage that reads the same once white space, dashes and quotation marks are spelled one way and Markdown marks are left out.
// What it returns is the document's own bytes, so a later pass finds them in the document as they are.
func Passage(document, quote string) (passage string, ok bool) {
	// A quote that is no UTF-8 could begin or end inside a rune of the document.
	if quote == "" || !utf8.ValidString(quote) {
		return "", false
	}
	if strings.Contains(document, quote) {
		return quote, true
	}
	// All white space is a space once compared: the quote's own, around it, counts for nothing.
	wanted := strings.Trim(compared(quote), " ")
	if wanted == "" {
		return "", false
	}
	at := strings.Index(compared(document), wanted)
	if at < 0 {
		return "", false
	}
	return valid(original(document, at, at+len(wanted)))
}

// valid is a passage found, unless it is no UTF-8: a mark left out between two bytes that are none can make them read as a rune.
func valid(passage string) (string, bool) {
	if !utf8.ValidString(passage) {
		return "", false
	}
	return passage, true
}

// compared is a text in the one spelling two texts are compared in.
func compared(text string) string {
	var b strings.Builder
	// Never longer than the text: a run of white space becomes one byte, a mark nothing, a mark of punctuation its ASCII one.
	b.Grow(len(text))
	st := walk{close: -1}
	for i := 0; i < len(text); {
		spelled, size, after := next(text[i:], st)
		b.WriteString(spelled)
		st = after
		i += size
	}
	return b.String()
}

// original is the part of a document that compared spells as its bytes from one offset to another: a second walk, so that no offsets are kept for a document that may be large.
func original(text string, from, to int) string {
	first, written := 0, 0
	st := walk{close: -1}
	for i := 0; i < len(text); {
		spelled, size, after := next(text[i:], st)
		if written <= from {
			first = i
		}
		written += len(spelled)
		st = after
		i += size
		if written >= to {
			return text[first:i]
		}
	}
	return text[first:]
}

// walk is what a walk over a text knows of what it has passed.
type walk struct {
	inSpace bool // the last thing spelled was white space
	close   int  // bytes to the "]" of the link being read; -1 when there is none
	target  int  // the size of that link's "](target)"
}

// next is the first rune of a text, or the Markdown mark it begins, as compared spells it, its size in the text, and the walk after it.
// White space that follows white space is spelled as nothing; a mark is spelled as nothing between whatever comes before and after it.
func next(text string, st walk) (spelled string, size int, after walk) {
	spelled, size, after = unit(text, st)
	if st.close > 0 {
		// Nothing but the "]" itself ends where the link's text ends, so this never passes it.
		after.close = st.close - size
	}
	return spelled, size, after
}

// unit is next without counting down to the "]" of an open link.
func unit(text string, st walk) (string, int, walk) {
	after := st
	if st.close == 0 {
		// The "](target)" of the link whose text was just read.
		after.close = -1
		return "", st.target, after
	}
	r, size := utf8.DecodeRuneInString(text)
	switch {
	case r == '`':
		// A run is one mark, so a long run is read once. What follows it, a code fence's info string too, is text.
		return "", len(text) - len(strings.TrimLeft(text, "`")), after
	case r == '*':
		return "", 1, after
	case r == '[' && st.close < 0:
		if at, target := link(text); at > 0 {
			after.close, after.target = at-1, target
			return "", 1, after
		}
	case unicode.IsSpace(r):
		after.inSpace = true
		if st.inSpace {
			return "", size, after
		}
		return " ", size, after
	case r >= 0x2010 && r <= 0x2015, r == 0x2212:
		after.inSpace = false
		return "-", size, after
	case r == 0x2018, r == 0x2019, r == 0x201A, r == 0x201B, r == 0x2032:
		after.inSpace = false
		return "'", size, after
	case r == 0x201C, r == 0x201D, r == 0x201E, r == 0x201F, r == 0x2033:
		after.inSpace = false
		return `"`, size, after
	}
	after.inSpace = false
	// The bytes and not the rune: a byte that is not UTF-8 stays equal to itself only.
	return text[:size], size, after
}

// link is, for a text that begins with "[", the offset of the "]" that closes it as a link and the size of the "](target)" after it; 0 and 0 when it opens none.
// It looks no further than the line or the next "[", so no byte is looked at for two links and the walk stays linear.
func link(text string) (at, target int) {
	for i := 1; i < len(text); i++ {
		switch text[i] {
		case '\n', '[':
			return 0, 0
		case ']':
			if t := linkTarget(text[i:]); t > 0 {
				return i, t
			}
			return 0, 0
		}
	}
	return 0, 0
}

// linkTarget is the size of a link's end that begins the text: "](", a target without white space or brackets whose parentheses pair, and ")"; 0 otherwise.
func linkTarget(text string) int {
	if !strings.HasPrefix(text, "](") {
		return 0
	}
	depth := 1
	for i := 2; i < len(text); {
		r, size := utf8.DecodeRuneInString(text[i:])
		switch {
		case unicode.IsSpace(r), r == '[', r == ']':
			return 0
		case r == '(':
			depth++
		case r == ')':
			depth--
			if depth == 0 {
				if i == 2 {
					return 0
				}
				return i + 1
			}
		}
		i += size
	}
	return 0
}
