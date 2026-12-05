// Package rootfile holds what the cache and the dataset directory both ask of a directory opened as an os.Root.
package rootfile

import (
	"crypto/rand"
	"errors"
	"fmt"
	"os"
)

// ErrNotRegular is Open's error for anything but the regular file it looked at.
var ErrNotRegular = errors.New("not a regular file")

// Link is the hard link everything is published by: it fails when the new name is taken. A test replaces it to fail a link or to act just before one.
var Link = (*os.Root).Link

// Open opens a regular file to read: a link at the name is not followed and a FIFO is not waited for.
// beforeOpen is nil outside tests: it runs between the look and the open.
func Open(root *os.Root, name string, beforeOpen func()) (*os.File, error) {
	seen, err := root.Lstat(name)
	if err != nil {
		return nil, err
	}
	if !seen.Mode().IsRegular() {
		return nil, ErrNotRegular
	}
	if beforeOpen != nil {
		beforeOpen()
	}
	file, err := root.OpenFile(name, openFlags, 0)
	if err != nil {
		return nil, err
	}
	// On the handle: the name can lead to something else since the look.
	if opened, err := file.Stat(); err != nil || !opened.Mode().IsRegular() || !os.SameFile(seen, opened) {
		file.Close()
		return nil, ErrNotRegular
	}
	return file, nil
}

// TempName is a name no other run picks.
func TempName() string {
	return ".datagen-" + rand.Text() + ".tmp"
}

// ProbeLinks makes a hard link between two temporary names and removes both; what names the directory in the error ("output", "cache").
func ProbeLinks(root *os.Root, what string) error {
	first, second := TempName(), TempName()
	// Exclusive: nothing planted at the name is written through.
	file, err := root.OpenFile(first, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return err
	}
	// Taken on the handle: what the names are compared with before they are removed.
	own, err := file.Stat()
	file.Close()
	if err != nil {
		return err
	}
	if err = Link(root, first, second); err != nil {
		err = fmt.Errorf("the %s directory needs a filesystem with hard links: %w", what, err)
	} else {
		err = removeOwn(root, second, own)
	}
	// The first name is cleaned up whatever happened to the second, and its failure is told too.
	if firstErr := removeOwn(root, first, own); err == nil {
		return firstErr
	} else if firstErr != nil {
		return fmt.Errorf("%w; %w", err, firstErr)
	}
	return err
}

// removeOwn removes the name only while it still is the file the probe created.
func removeOwn(root *os.Root, name string, own os.FileInfo) error {
	now, err := root.Lstat(name)
	if err != nil {
		return err
	}
	if !os.SameFile(own, now) {
		return fmt.Errorf("%s is no longer the file the hard link probe created; it is left as it is", name)
	}
	return root.Remove(name)
}
