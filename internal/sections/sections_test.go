package sections

import (
	"reflect"
	"strings"
	"testing"
	"unicode/utf8"
)

func check(t *testing.T, name, text string, max int, want []string) {
	t.Helper()
	got := Split(text, max)
	if !reflect.DeepEqual(got, want) {
		t.Errorf("%s: Split = %q, want %q", name, got, want)
	}
	for _, doc := range got {
		if n := utf8.RuneCountInString(doc); n > max {
			t.Errorf("%s: a document has %d runes, over %d", name, n, max)
		}
	}
}

func TestHeadings(t *testing.T) {
	cases := []struct {
		name, text string
		want       []string
	}{
		{"text before the first heading is a section", "intro\n# A\nbody a\n## B\nbody b\n",
			[]string{"intro", "# A\nbody a", "## B\nbody b"}},
		{"up to three spaces, six hashes, a tab or the end of the line", "   ###### six\nx\n#\ny\n#\tt\nz\n",
			[]string{"   ###### six\nx", "#\ny", "#\tt\nz"}},
		{"not headings", "# A\n####### seven\n#hash\n    # indented code\n",
			[]string{"# A\n####### seven\n#hash\n    # indented code"}},
		{"a hash line inside a backtick fence", "# A\n```\n# not a heading\n```\n# B\nb",
			[]string{"# A\n```\n# not a heading\n```", "# B\nb"}},
		{"a tilde fence; backticks do not close it", "# A\n~~~go\n```\n# no\n~~~\n# B\nb",
			[]string{"# A\n~~~go\n```\n# no\n~~~", "# B\nb"}},
		{"a longer closing fence closes; a shorter one does not", "# A\n````\n```\n# no\n`````  \n# B\nb",
			[]string{"# A\n````\n```\n# no\n`````  ", "# B\nb"}},
		{"a closing fence with text after it does not close", "# A\n```\n``` x\n# no\n```\n# B\nb",
			[]string{"# A\n```\n``` x\n# no\n```", "# B\nb"}},
		{"a backtick in a backtick fence's info string makes it text", "# A\n```bad`info\n# Real\nbody",
			[]string{"# A\n```bad`info", "# Real\nbody"}},
		{"a tilde fence's info string may hold a backtick", "# A\n~~~a`b\n# no\n~~~\n# B\nb",
			[]string{"# A\n~~~a`b\n# no\n~~~", "# B\nb"}},
		{"a heading over a body of other whitespace is left out", "# Empty\n\u00a0\n\u3000\n# Real\nbody",
			[]string{"# Real\nbody"}},
		{"an unclosed fence runs to the end", "# A\n```\n# no\n# still no\n",
			[]string{"# A\n```\n# no\n# still no"}},
		{"blank and heading-only sections are left out", "\n  \n# Empty\n\n\t\n## Has\ntext\n# Last\n\n",
			[]string{"## Has\ntext"}},
		{"blank lines around a section are trimmed, line ends kept", "\n\n# A  \n\nline  \n\n\n# B\nb",
			[]string{"# A  \n\nline  ", "# B\nb"}},
	}
	for _, tc := range cases {
		check(t, tc.name, tc.text, 100, tc.want)
	}
}

func TestMultibyteAtTheLimit(t *testing.T) {
	exact := strings.Repeat("é", 3) + "€"
	check(t, "exactly max runes", exact, 4, []string{exact})
	// Four runes are nine bytes: a byte count would cut this.
	check(t, "one rune over max is cut between runes", exact+"ü", 4, []string{exact, "ü"})
}

func TestPacking(t *testing.T) {
	// Paragraphs: "aaa" + blank + "bbb" is 8, at max; "ccc" goes on.
	check(t, "paragraphs packed greedily", "aaa\n\nbbb\n\n\nccc", 8, []string{"aaa\n\nbbb", "ccc"})
	// A paragraph over max is cut at its lines; the lines are packed and the heading joins them.
	check(t, "lines packed greedily", "# H\n\nl1\nl2\nl3\nl4", 8, []string{"# H\n\nl1", "l2\nl3\nl4"})
	// A line over max is cut every max runes; what is left joins the next line.
	check(t, "runes", "abcdefghi\nx", 4, []string{"abcd", "efgh", "i\nx"})
	// Nothing but the blank lines at cuts is dropped.
	text := "# T\n\n" + strings.Repeat("word ", 30) + "\n\nend\nmore"
	joined := strings.Join(Split(text, 16), "")
	if strip := func(s string) string { return strings.NewReplacer("\n", "", " ", "").Replace(s) }; strip(joined) != strip(text) {
		t.Errorf("text was lost: %q", joined)
	}
}

func TestShortSectionIsNotRestyled(t *testing.T) {
	text := "# A\n\n\npara  \n\n\nnext\t"
	check(t, "under max", text, 100, []string{text})
}

func TestEndsInFence(t *testing.T) {
	cases := []struct {
		name string
		text string
		want bool
	}{
		{"no text", "", false},
		{"no fence", "Run `make`.", false},
		{"closed", "```sh\nmake\n```\nDone.", false},
		{"open", "```sh\nmake", true},
		{"only the opening line", "Run:\n```sh", true},
		{"Windows line ends", "```sh\r\nmake\r\n```\r\n", false},
		{"tildes, with backticks inside", "~~~\n```\n~~~", false},
		{"tildes left open", "~~~\n```", true},
		{"closed by a longer fence", "```\nmake\n`````", false},
		{"not closed by a shorter fence", "````\nmake\n```", true},
		{"not closed by a fence with an info string", "```\nmake\n```sh", true},
		{"in a bullet", "- ```sh\n  make\n  ```", false},
		{"in a numbered item, deeper than a paragraph", "10. Run:\n\n    ```sh\n    make\n    ```", false},
		{"left open in a numbered item", "1. ```sh\n   make", true},
		{"in a quote", "> ```sh\n> make\n> ```", false},
		{"left open in a quote", "> ```sh\n> make", true},
		{"left open in a quote, with line ends after it", "> ```sh\n> make\n\n", true},
		{"closed in a quote, with a line end after it", "> ```sh\n> make\n> ```\n", false},
		{"ended with its quote", "> ```sh\n> make\n\nDone.", false},
		{"a block right after a quote that ends one", "> ```\n> a\n```\nb", true},
		{"a quote sign inside a block", "```\n> ```\n```", false},
		{"a second block left open", "```\na\n```\n```\nb", true},
		{"three backticks in a sentence", "A fence starts with ``` on its own line.", false},
		{"a code span on its own line", "```make```", false},
	}
	for _, tc := range cases {
		if got := EndsInFence(tc.text); got != tc.want {
			t.Errorf("%s: EndsInFence(%q) = %v, want %v", tc.name, tc.text, got, tc.want)
		}
	}
}
