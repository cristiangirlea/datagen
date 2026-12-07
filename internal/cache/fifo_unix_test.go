//go:build linux || darwin

package cache

import "syscall"

func mkfifo(path string) error {
	return syscall.Mkfifo(path, 0o644)
}
