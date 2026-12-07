//go:build !linux && !darwin

package cache

import "errors"

func mkfifo(string) error {
	return errors.New("this system has no FIFO at a file name")
}
