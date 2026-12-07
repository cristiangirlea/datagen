//go:build !unix

package rootfile

import "os"

// No file here blocks the open the way a FIFO does on Unix.
const openFlags = os.O_RDONLY
