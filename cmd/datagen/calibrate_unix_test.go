//go:build unix

package main

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"syscall"
	"testing"
	"time"
)

func TestAnInterruptEndsACalibrationThatWaitsOnAFile(t *testing.T) {
	// A recipe file no one writes: opening it waits for a writer.
	fifo := filepath.Join(t.TempDir(), "recipe.json")
	if err := syscall.Mkfifo(fifo, 0o600); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	var stdout, stderr bytes.Buffer
	ended := make(chan int, 1)
	in := t.TempDir()
	go func() { ended <- calibrate(ctx, []string{fifo, "--in", in, "--labels", fifo}, &stdout, &stderr) }()
	time.Sleep(100 * time.Millisecond)
	cancel()
	select {
	case code := <-ended:
		if code != 1 || stdout.Len() != 0 || stderr.String() != "datagen: interrupted; no file was written\n" {
			t.Errorf("exit %d, stdout %q, stderr %q", code, stdout.String(), stderr.String())
		}
	case <-time.After(10 * time.Second):
		t.Fatal("the interrupt did not end the calibration")
	}
	// Let the calibration that still waits open the file and end.
	if w, err := os.OpenFile(fifo, os.O_WRONLY, 0); err == nil {
		w.Close()
	}
}
