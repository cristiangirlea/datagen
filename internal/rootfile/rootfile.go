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
	// Open until both names are cleaned up: what the names are compared with before they are removed.
	defer file.Close()
	if err = Link(root, first, second); err != nil {
		err = fmt.Errorf("the %s directory needs a filesystem with hard links: %w", what, err)
	} else {
		err = RemoveOwn(root, second, file)
	}
	// The first name is cleaned up whatever happened to the second, and its failure is told too.
	if firstErr := RemoveOwn(root, first, file); err == nil {
		return firstErr
	} else if firstErr != nil {
		return fmt.Errorf("%w; %w", err, firstErr)
	}
	return err
}

// Pin opens the file at name to read, and only if it is the file created is open on: a handle that holds its identity once created is closed.
// Call it right after the exclusive create, while created is open, so the comparison cannot meet a reused identity.
func Pin(root *os.Root, name string, created *os.File) (*os.File, error) {
	own, err := created.Stat()
	if err != nil {
		return nil, err
	}
	pin, err := root.OpenFile(name, openFlags, 0)
	if err != nil {
		return nil, err
	}
	now, err := pin.Stat()
	if err == nil && !os.SameFile(own, now) {
		err = fmt.Errorf("%s is no longer the file this run created", name)
	}
	if err != nil {
		pin.Close()
		return nil, err
	}
	return pin, nil
}

// RemoveOwn removes the name only while it still leads to the file own is open on; with own closed it removes nothing.
// An open file's identity cannot be given to a file put at the name. A swap between the look and the remove is not caught: the standard library has no remove that checks.
func RemoveOwn(root *os.Root, name string, own *os.File) error {
	held, err := own.Stat()
	if err != nil {
		return fmt.Errorf("%s is left as it is: %w", name, err)
	}
	now, err := root.Lstat(name)
	if err != nil {
		return err
	}
	if !os.SameFile(held, now) {
		return fmt.Errorf("%s is no longer the file this run created; it is left as it is", name)
	}
	return root.Remove(name)
}
