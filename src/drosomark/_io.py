"""Atomic writes and a cross-process file lock.

An interrupted write must never leave a half-written annotation or ledger, and two writers that
read, check and rewrite one file must take turns, or the second silently drops the first one's
rows.
"""
from __future__ import annotations

import os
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


def _current_umask() -> int:
    old = os.umask(0)
    os.umask(old)
    return old


# Read once at import, because reading it means setting it, which is not safe while threads run.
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
        os.replace(tmp, dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def atomic_csv(df: pd.DataFrame, dest: str | Path) -> None:
    """Write `df` to `dest` atomically, without the index.

    UTF-8 and `\\n` line endings are named rather than left to the platform, so the same rows hash
    the same everywhere.
    """
    text = df.to_csv(index=False, lineterminator="\n")
    _atomic_bytes(text.encode("utf-8"), Path(dest))


def atomic_text(text: str, dest: str | Path) -> None:
    """Write `text` to `dest` atomically, as UTF-8."""
    _atomic_bytes(text.encode("utf-8"), Path(dest))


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

    The lock is taken on `<path>.lock`, through the operating system (`flock` on POSIX, `msvcrt`
    on Windows), so it excludes other processes and other threads alike, and it is released when
    its holder exits, however it exits: a crashed writer leaves no stale lock behind. The lock file
    itself is left in place; deleting it would let two writers lock two different files.

    Raises TimeoutError when the lock is not free within `timeout_s` seconds.
    """
    lock_path = Path(str(path) + LOCK_SUFFIX)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    in_process = _thread_lock(os.path.abspath(lock_path))
    if not in_process.acquire(timeout=timeout_s):
        raise TimeoutError(f"{path} is locked by another writer in this process; try again.")
    try:
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            deadline = time.monotonic() + timeout_s
            while not _try_os_lock(fd):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{path} stayed locked for {timeout_s:g} s by another "
                                       f"writer (lock file {lock_path}); try again.")
                time.sleep(LOCK_POLL_S)
            try:
                yield
            finally:
                _os_unlock(fd)
        finally:
            os.close(fd)
    finally:
        in_process.release()
