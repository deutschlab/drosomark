"""Atomic writes and a cross-process file lock.

An interrupted write never leaves a half-written file, and writers that read, check and rewrite
one file take turns.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

LOCK_SUFFIX = ".lock"
LOCK_TIMEOUT_S = 30.0
LOCK_POLL_S = 0.01
# On Windows a file another program holds open cannot be replaced; the rename is tried again
# this many times, this far apart, before the error is raised.
REPLACE_TRIES = 20
REPLACE_WAIT_S = 0.1


def _current_umask() -> int:
    old = os.umask(0)
    os.umask(old)
    return old


# Read once at import: reading the umask sets it, which is unsafe while threads run.
_UMASK = _current_umask()


def default_file_mode() -> int:
    """The mode a plain `open(..., "w")` gives a new file under the current umask."""
    return 0o666 & ~_UMASK


def _atomic_bytes(data: bytes, dest: Path) -> None:
    """Write `data` to a uniquely named temporary file beside `dest`, flush it to disk, and rename
    it over `dest`. The temporary file is removed when anything fails."""
    dest = Path(dest)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        # mkstemp creates the file readable by its owner only; give it the mode a plain write would.
        mode = (dest.stat().st_mode & 0o7777) if dest.exists() else default_file_mode()
        os.chmod(tmp, mode)
        _replace(tmp, dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _replace(src: str, dest: Path) -> None:
    """`os.replace`. On Windows it is tried again for a while when another program holds `dest`
    open; elsewhere a PermissionError is a real one and is raised at once."""
    for i in range(REPLACE_TRIES):
        try:
            os.replace(src, dest)
            return
        except PermissionError as exc:
            if os.name != "nt":
                raise
            if i == REPLACE_TRIES - 1:
                raise PermissionError(f"cannot replace {dest}: another program has it open. "
                                      f"Close any program that has {dest.name} open (a "
                                      "spreadsheet, an editor), then try again.") from exc
            time.sleep(REPLACE_WAIT_S)


def csv_bytes(df: pd.DataFrame) -> bytes:
    """`df` as CSV without the index, UTF-8 with `\\n` line endings, so the same rows give the
    same bytes on every platform."""
    return df.to_csv(index=False, lineterminator="\n").encode("utf-8")


def atomic_csv(df: pd.DataFrame, dest: str | Path) -> None:
    """Write `csv_bytes(df)` to `dest` atomically."""
    _atomic_bytes(csv_bytes(df), Path(dest))


def atomic_bytes(data: bytes, dest: str | Path) -> None:
    """Write `data` to `dest` atomically."""
    _atomic_bytes(data, Path(dest))


def atomic_text(text: str, dest: str | Path) -> None:
    """Write `text` to `dest` atomically, as UTF-8."""
    _atomic_bytes(text.encode("utf-8"), Path(dest))


def empty_or_absent(dest: str | Path) -> bool:
    """True when `dest` does not exist or is an empty folder."""
    dest = Path(dest)
    return not dest.exists() or (dest.is_dir() and not any(dest.iterdir()))


@contextmanager
def staged_folder(dest: str | Path) -> Iterator[Path]:
    """A new folder to fill, moved to `dest` when the block ends and removed when it raises, so
    `dest` gets everything or nothing.

    `dest` must not exist or be an empty folder (ValueError). The folder is made beside `dest`,
    so the move is a rename on one filesystem. An empty `dest` is removed just before the move
    and made again when the move fails.
    """
    dest = Path(dest)
    if not empty_or_absent(dest):
        raise ValueError(f"{dest} is not an empty folder. Nothing was written; choose a folder "
                         "that does not exist yet or is empty.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp"))
    removed_mode = None
    try:
        os.chmod(tmp, 0o777 & ~_UMASK)
        yield tmp
        if dest.exists():
            removed_mode = dest.stat().st_mode & 0o7777
            dest.rmdir()
        os.replace(tmp, dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        if removed_mode is not None and not dest.exists():
            dest.mkdir()
            os.chmod(dest, removed_mode)
        raise


def lock_path(path: str | Path) -> Path:
    """The lock file `file_lock` holds for `path`."""
    return Path(str(path) + LOCK_SUFFIX)


def is_lock_file(path: str | Path) -> bool:
    """True for a lock file `file_lock` leaves beside the file it guards."""
    return Path(path).name.endswith(LOCK_SUFFIX)


_THREAD_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


def _thread_lock(key: str) -> threading.Lock:
    with _THREAD_LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(key, threading.Lock())


def _try_os_lock(fd: int) -> bool:
    if os.name == "nt":
        import msvcrt
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    import fcntl
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _os_unlock(fd: int) -> None:
    if os.name == "nt":
        import msvcrt
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_UN)


@contextmanager
def file_lock(path: str | Path, timeout_s: float = LOCK_TIMEOUT_S) -> Iterator[None]:
    """Hold an exclusive lock on `path` for the duration of the block.

    The lock is an OS lock on `<path>.lock` (`flock` or `msvcrt`), so it excludes other processes
    and threads and is released however its holder exits. The lock file is left in place. Raises
    TimeoutError when the lock is not free within `timeout_s` seconds in all.
    """
    deadline = time.monotonic() + timeout_s
    lock = lock_path(path)
    lock.parent.mkdir(parents=True, exist_ok=True)
    in_process = _thread_lock(os.path.abspath(lock))
    if not in_process.acquire(timeout=max(0.0, timeout_s)):
        raise TimeoutError(f"{path} is locked by another writer in this process; try again.")
    try:
        fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            while not _try_os_lock(fd):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{path} stayed locked for {timeout_s:g} s by another "
                                       f"writer (lock file {lock}); try again.")
                time.sleep(LOCK_POLL_S)
            try:
                yield
            finally:
                _os_unlock(fd)
        finally:
            os.close(fd)
    finally:
        in_process.release()
