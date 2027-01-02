package runner

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/cristiangirlea/datagen/internal/bridge"
	"github.com/cristiangirlea/datagen/internal/corpus"
	"github.com/cristiangirlea/datagen/internal/rootfile"
	"github.com/cristiangirlea/datagen/internal/sections"
)

// CorpusOptions builds the corpus file Out from the Markdown files and directories in Paths, relative to the current folder.
type CorpusOptions struct {
	Out      string
	MaxChars int
	Paths    []string
}

// CorpusSummary counts what was written; Longest is in characters (runes).
type CorpusSummary struct {
	Documents, Files, Longest int
}

// BuildCorpus writes the corpus once: an existing Out is refused, and a failure or cancellation leaves no file behind.
// Its errors name files, ids and line numbers, never a document's text.
func BuildCorpus(ctx context.Context, opt CorpusOptions) (CorpusSummary, error) {
	var sum CorpusSummary
	switch {
	case opt.MaxChars < 1 || opt.MaxChars > bridge.MaxTextChars:
		return sum, fmt.Errorf("max characters must be 1 to %d", bridge.MaxTextChars)
	case len(opt.Paths) == 0:
		return sum, errors.New("no Markdown file or directory given")
	case opt.Out == "":
		return sum, errors.New("no output file given")
	}
	outRoot, name, err := openOutput(opt.Out)
	if err != nil {
		return sum, err
	}
	defer outRoot.Close()

	root, err := os.OpenRoot(".")
	if err != nil {
		return sum, err
	}
	defer root.Close()
	files, err := markdownFiles(root, opt.Paths)
	if err != nil {
		return sum, err
	}

	var out bytes.Buffer
	enc := json.NewEncoder(&out)
	enc.SetEscapeHTML(false)
	for _, file := range files {
		if err := ctx.Err(); err != nil {
			return sum, err
		}
		text, err := readMarkdown(root, file)
		if err != nil {
			return sum, fmt.Errorf("%s: %w", file, err)
		}
		n := 0
		for _, doc := range sections.Split(text, opt.MaxChars) {
			// The bridge refuses a text of nothing but whitespace, so such a piece is no document.
			if bridge.CheckText(doc, true) != nil {
				continue
			}
			n++
			id := file + "#" + strconv.Itoa(n)
			if err := enc.Encode(struct {
				ID   string `json:"id"`
				Text string `json:"text"`
			}{id, doc}); err != nil {
				return sum, fmt.Errorf("%s: %w", id, err)
			}
			if out.Len() > corpus.MaxFileBytes {
				return sum, fmt.Errorf("the corpus would be larger than %d bytes (at %s)", corpus.MaxFileBytes, id)
			}
			sum.Documents++
			sum.Longest = max(sum.Longest, utf8.RuneCountInString(doc))
		}
		sum.Files++
	}
	if sum.Documents == 0 {
		return sum, errors.New("no documents: the files hold no section with text")
	}
	// What a qa recipe will read must load.
	if _, err := corpus.Parse(out.Bytes()); err != nil {
		return sum, fmt.Errorf("the corpus would not load: %w", err)
	}
	if err := publishOnce(ctx, outRoot, name, out.Bytes()); err != nil {
		var cleanup *publishedCleanupError
		if errors.As(err, &cleanup) {
			err = fmt.Errorf("the corpus is written, but its temporary file is left: %w", cleanup.err)
		}
		return sum, fmt.Errorf("output %s: %w", opt.Out, err)
	}
	return sum, nil
}

// outputFolder is the folder of the path as it is written: filepath.Dir would take link/.. away before the link is followed.
func outputFolder(out string) string {
	dir, _ := filepath.Split(out)
	return dir + "."
}

// openOutput opens the folder the output goes into, which must exist, and refuses an output that is there already.
func openOutput(out string) (*os.Root, string, error) {
	name := filepath.Base(out)
	if name == "." || name == ".." || strings.HasSuffix(out, string(filepath.Separator)) || strings.HasSuffix(out, "/") {
		return nil, "", fmt.Errorf("output %s must name a file", out)
	}
	root, err := os.OpenRoot(outputFolder(out))
	if err != nil {
		return nil, "", fmt.Errorf("output folder: %w", err)
	}
	_, err = root.Lstat(name)
	if err == nil {
		err = errors.New("exists; it is left as it is")
	}
	if !errors.Is(err, fs.ErrNotExist) {
		root.Close()
		return nil, "", fmt.Errorf("output %s: %w", out, err)
	}
	return root, name, nil
}

// memberPath is the given path, cleaned with forward slashes, when it stays inside the current folder.
func memberPath(given string) (string, error) {
	p := given
	if runtime.GOOS == "windows" {
		p = strings.ReplaceAll(p, `\`, "/")
	}
	if p == "" || filepath.IsAbs(given) || filepath.VolumeName(given) != "" || strings.HasPrefix(p, "/") {
		return "", fmt.Errorf("%s: the path must be relative to the current folder", given)
	}
	p = path.Clean(p)
	if p == ".." || strings.HasPrefix(p, "../") {
		return "", fmt.Errorf("%s: the path must stay inside the current folder", given)
	}
	return p, nil
}

// markdownFiles lists the files in the order given; a directory gives its regular *.md files in name order.
func markdownFiles(root *os.Root, given []string) ([]string, error) {
	var files []string
	from := map[string]string{}
	add := func(file, arg string) error {
		if first, seen := from[file]; seen {
			return fmt.Errorf("%s is given twice (by %s and by %s): its ids would repeat", file, first, arg)
		}
		from[file] = arg
		files = append(files, file)
		return nil
	}
	for _, arg := range given {
		p, err := memberPath(arg)
		if err != nil {
			return nil, err
		}
		info, err := root.Lstat(filepath.FromSlash(p))
		if err != nil {
			return nil, err
		}
		switch {
		case info.IsDir():
			// The root's file system follows no link out of the folder, and WalkDir does not enter a linked directory.
			err = fs.WalkDir(root.FS(), p, func(file string, d fs.DirEntry, err error) error {
				if err != nil {
					return err
				}
				if d.Type().IsRegular() && strings.HasSuffix(d.Name(), ".md") {
					return add(file, arg)
				}
				return nil
			})
		case info.Mode().IsRegular():
			err = add(p, arg)
		default:
			err = fmt.Errorf("%s is not a regular file or a directory", p)
		}
		if err != nil {
			return nil, err
		}
	}
	return files, nil
}

// readMarkdown reads a file as UTF-8 text with LF line ends and no byte order mark.
func readMarkdown(root *os.Root, file string) (string, error) {
	f, err := rootfile.Open(root, filepath.FromSlash(file), nil)
	if errors.Is(err, rootfile.ErrNotRegular) {
		return "", errors.New("is not a regular file")
	}
	if err != nil {
		return "", err
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, corpus.MaxFileBytes+1))
	if err != nil {
		return "", err
	}
	if len(data) > corpus.MaxFileBytes {
		return "", fmt.Errorf("is larger than %d bytes", corpus.MaxFileBytes)
	}
	if !utf8.Valid(data) {
		bad := 0
		for {
			r, size := utf8.DecodeRune(data[bad:])
			if r == utf8.RuneError && size == 1 {
				break
			}
			bad += size
		}
		return "", fmt.Errorf("line %d is not valid UTF-8", 1+bytes.Count(data[:bad], []byte("\n")))
	}
	data = bytes.TrimPrefix(data, []byte("\xef\xbb\xbf"))
	return strings.ReplaceAll(string(data), "\r\n", "\n"), nil
}

// publishedCleanupError means the final name is already committed.
type publishedCleanupError struct{ err error }

func (e *publishedCleanupError) Error() string {
	return fmt.Sprintf("the output is written, but temporary file cleanup failed: %v", e.err)
}
func (e *publishedCleanupError) Unwrap() error { return e.err }

// publishOnce writes data under a temporary name and links it to name, which must still be free; temporary cleanup follows publication.
func publishOnce(ctx context.Context, root *os.Root, name string, data []byte) (err error) {
	tmp := rootfile.TempName()
	// Exclusive: nothing planted at the name is written through.
	file, err := root.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return err
	}
	pin, err := rootfile.Pin(root, tmp, file)
	if err != nil {
		rootfile.RemoveOwn(root, tmp, file)
		file.Close()
		return err
	}
	defer func() {
		if removeErr := rootfile.RemoveOwn(root, tmp, pin); removeErr != nil && err == nil {
			err = &publishedCleanupError{err: removeErr}
		}
		pin.Close()
	}()
	_, err = file.Write(data)
	if err == nil {
		err = file.Sync()
	}
	if closeErr := file.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		return err
	}
	// The last point where a cancelled build stops with nothing in place.
	if err := ctx.Err(); err != nil {
		return err
	}
	// A link never replaces a file that appeared at the name meanwhile.
	return rootfile.Link(root, tmp, name)
}
