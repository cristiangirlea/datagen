//go:build unix

package rootfile

import (
	"os"
	"syscall"
)

// Without O_NONBLOCK, opening a FIFO waits for a writer that never comes.
const openFlags = os.O_RDONLY | syscall.O_NONBLOCK
