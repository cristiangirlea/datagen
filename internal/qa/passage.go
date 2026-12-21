package qa

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

// Passage finds a quote in its document: the quote itself when it is there byte for byte, otherwise the first passage that reads the same once white space, dashes and quotation marks are spelled one way.
// What it returns is the document's own bytes, so a later pass finds them in the document as they are.
func Passage(document, quote string) (passage string, ok bool) {
	// A quote that is no UTF-8 could begin or end inside a rune of the document.
	if quote == "" || !utf8.ValidString(quote) {
		return "", false
	}
	if strings.Contains(document, quote) {
		return quote, true
	}
	// All white space is a space by now: the quote's own, around it, counts for nothing.
	wanted := strings.Trim(compared(quote), " ")
	if wanted == "" {
		return "", false
	}
	at := strings.Index(compared(document), wanted)
	if at < 0 {
		return "", false
	}
	return original(document, at, at+len(wanted)), true
}

// compared is a text in the one spelling two texts are compared in.
func compared(text string) string {
	var b strings.Builder
	// Never longer than the text: a run of white space becomes one byte, a mark its ASCII one.
	b.Grow(len(text))
	inSpace := false
	for i := 0; i < len(text); {
		spelled, size, space := next(text[i:], inSpace)
		b.WriteString(spelled)
		inSpace = space
		i += size
	}
	return b.String()
}

// original is the part of the text that compared spells as its bytes from one offset to another: a second walk, so that no offsets are kept for a document that may be large.
func original(text string, from, to int) string {
	first, written, inSpace := 0, 0, false
	for i := 0; i < len(text); {
		spelled, size, space := next(text[i:], inSpace)
		if written <= from {
			first = i
		}
		written += len(spelled)
		inSpace = space
		i += size
		if written >= to {
			return text[first:i]
		}
	}
	return text[first:]
}

// next is the first rune of a text as compared spells it, its size in the text, and whether it is white space; one that follows white space is spelled as nothing.
func next(text string, inSpace bool) (spelled string, size int, space bool) {
	r, size := utf8.DecodeRuneInString(text)
	switch {
	case unicode.IsSpace(r):
		if inSpace {
			return "", size, true
		}
		return " ", size, true
	case r >= 0x2010 && r <= 0x2015, r == 0x2212:
		return "-", size, false
	case r == 0x2018, r == 0x2019, r == 0x201A, r == 0x201B, r == 0x2032:
		return "'", size, false
	case r == 0x201C, r == 0x201D, r == 0x201E, r == 0x201F, r == 0x2033:
		return `"`, size, false
	}
	// The bytes and not the rune: a byte that is not UTF-8 stays equal to itself only.
	return text[:size], size, false
}
