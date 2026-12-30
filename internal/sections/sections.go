// Package sections cuts Markdown into documents no longer than a number of characters (runes), at headings first.
package sections

import (
	"regexp"
	"strings"
	"unicode/utf8"

	"github.com/cristiangirlea/datagen/internal/bridge"
)

// Split cuts LF-ended Markdown before every ATX heading outside a fenced code block, and a section longer than max at
// blank lines, then at line ends, then every max runes. Blank and heading-only sections are left out; max is at least 1.
func Split(text string, max int) []string {
	var docs []string
	var lines []string
	heading := false
	flush := func() {
		docs = append(docs, section(lines, heading, max)...)
		lines = nil
	}
	var fenceChar byte
	fenceLen := 0
	for line := range strings.SplitSeq(text, "\n") {
		switch {
		case fenceLen > 0:
			if closesFence(line, fenceChar, fenceLen) {
				fenceLen = 0
			}
		case opensFence(line, &fenceChar, &fenceLen):
		case isHeading(line):
			flush()
			heading = true
		}
		lines = append(lines, line)
	}
	flush()
	return docs
}

// listMarker is one bullet or number of a list item, with the space after it.
var listMarker = regexp.MustCompile(`^(?:[-*+]|[0-9]{1,9}[.)])[ \t]+`)

// EndsInFence reports whether the text ends inside a fenced code block. Unlike Split it takes a fence at any
// indentation, right after a list marker and in a block quote, whose end closes it.
func EndsInFence(text string) bool {
	var char byte
	length := 0
	inQuote := false
	// Line ends after the last line are no line that ends a quote.
	for line := range strings.SplitSeq(strings.TrimRight(text, " \t\r\n"), "\n") {
		line = strings.Trim(line, " \t\r")
		plain := strings.TrimLeft(line, "> \t")
		quoted := strings.HasPrefix(line, ">")
		if length > 0 && inQuote && !quoted {
			length = 0
		}
		if length > 0 {
			// Outside a quote a ">" is part of the code.
			if inQuote {
				line = plain
			}
			if closesFence(line, char, length) {
				length = 0
			}
			continue
		}
		inQuote = quoted
		opensFence(plain[len(listMarker.FindString(plain)):], &char, &length)
	}
	return length > 0
}

// indented returns the line without up to three leading spaces; four make it indented code, which is neither heading nor fence.
func indented(line string) (string, bool) {
	for i := range 4 {
		if i == len(line) || line[i] != ' ' {
			return line[i:], true
		}
	}
	return "", false
}

func isHeading(line string) bool {
	rest, ok := indented(line)
	if !ok {
		return false
	}
	n := len(rest) - len(strings.TrimLeft(rest, "#"))
	if n < 1 || n > 6 {
		return false
	}
	return n == len(rest) || rest[n] == ' ' || rest[n] == '\t'
}

// opensFence sets the fence's character and length when the line opens one.
func opensFence(line string, char *byte, length *int) bool {
	rest, ok := indented(line)
	if !ok || rest == "" || (rest[0] != '`' && rest[0] != '~') {
		return false
	}
	n := len(rest) - len(strings.TrimLeft(rest, rest[:1]))
	// A backtick fence's info string holds no backtick; otherwise the line is text.
	if n < 3 || (rest[0] == '`' && strings.Contains(rest[n:], "`")) {
		return false
	}
	*char, *length = rest[0], n
	return true
}

func closesFence(line string, char byte, length int) bool {
	rest, ok := indented(line)
	if !ok {
		return false
	}
	trimmed := strings.TrimLeft(rest, string(char))
	return len(rest)-len(trimmed) >= length && strings.Trim(trimmed, " \t") == ""
}

// blank is whitespace as the bridge sees it, so no kept section is one the bridge refuses.
func blank(line string) bool {
	return bridge.Blank(line)
}

// section trims the blank lines around one section and cuts it to max.
func section(lines []string, heading bool, max int) []string {
	for len(lines) > 0 && blank(lines[0]) {
		lines = lines[1:]
	}
	for len(lines) > 0 && blank(lines[len(lines)-1]) {
		lines = lines[:len(lines)-1]
	}
	if len(lines) == 0 || (heading && len(lines) == 1) {
		return nil
	}
	text := strings.Join(lines, "\n")
	if utf8.RuneCountInString(text) <= max {
		return []string{text}
	}
	return pack(pieces(lines, max), max)
}

// piece is a part of a long section that is never cut, with what joins it to the part before it in the same chunk.
type piece struct {
	sep, text string
	runes     int
}

// pieces is the section as paragraphs, a paragraph over max as its lines, and a line over max as runs of max runes.
func pieces(lines []string, max int) []piece {
	var out []piece
	var paragraphs [][]string
	start := -1
	for i := 0; i <= len(lines); i++ {
		end := i == len(lines) || blank(lines[i])
		switch {
		case !end && start < 0:
			start = i
		case end && start >= 0:
			paragraphs = append(paragraphs, lines[start:i])
			start = -1
		}
	}
	for p, paragraph := range paragraphs {
		sep := "\n\n"
		if p == 0 {
			sep = ""
		}
		text := strings.Join(paragraph, "\n")
		if n := utf8.RuneCountInString(text); n <= max {
			out = append(out, piece{sep, text, n})
			continue
		}
		for l, line := range paragraph {
			if l > 0 {
				sep = "\n"
			}
			for len(line) > 0 {
				// Cut after max runes, never inside one.
				cut, n := 0, 0
				for cut < len(line) && n < max {
					_, size := utf8.DecodeRuneInString(line[cut:])
					cut += size
					n++
				}
				out = append(out, piece{sep, line[:cut], n})
				line, sep = line[cut:], ""
			}
		}
	}
	return out
}

// pack joins the pieces in order, each chunk as long as it can be without going over max.
func pack(parts []piece, max int) []string {
	var chunks []string
	var chunk strings.Builder
	runes := 0
	for _, p := range parts {
		sepRunes := utf8.RuneCountInString(p.sep)
		if runes > 0 && runes+sepRunes+p.runes <= max {
			chunk.WriteString(p.sep)
			chunk.WriteString(p.text)
			runes += sepRunes + p.runes
			continue
		}
		if runes > 0 {
			chunks = append(chunks, chunk.String())
			chunk.Reset()
		}
		// The separator at a cut is dropped.
		chunk.WriteString(p.text)
		runes = p.runes
	}
	if runes > 0 {
		chunks = append(chunks, chunk.String())
	}
	return chunks
}
