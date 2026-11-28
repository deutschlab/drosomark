"""Atomic writes: the mode a file gets, the order of flush and rename, and what a failed write
leaves behind; and the staged folder that is filled whole or not at all."""
import os
import stat
from pathlib import Path

import pytest

from drosomark import _io


def _mode(p):
    return stat.S_IMODE(p.stat().st_mode)


def test_a_new_file_gets_the_mode_a_plain_write_would(tmp_path):
    plain = tmp_path / "plain.txt"
    plain.write_text("x")
    p = tmp_path / "new.txt"
    _io.atomic_text("x", p)
    assert _mode(p) == _mode(plain) == _io.default_file_mode()


@pytest.mark.skipif(os.name == "nt", reason="chmod on Windows sets only the read-only flag")
def test_an_existing_file_keeps_its_mode(tmp_path):
    p = tmp_path / "kept.txt"
    p.write_text("old")
    os.chmod(p, 0o640)
    _io.atomic_text("new", p)
    assert p.read_text() == "new" and _mode(p) == 0o640


def test_the_temporary_file_is_on_disk_before_it_replaces_the_target(tmp_path, monkeypatch):
    calls = []
    real_fsync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: (calls.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr(os, "replace",
                        lambda a, b: (calls.append("replace"), real_replace(a, b))[1])
    _io.atomic_bytes(b"data", tmp_path / "f.bin")
    assert calls == ["fsync", "replace"]


@pytest.mark.parametrize("where", ["write", "fsync", "chmod", "replace"])
def test_a_write_that_fails_before_the_rename_leaves_the_old_file_and_no_temporary(
        tmp_path, monkeypatch, where):
    p = tmp_path / "f.csv"
    p.write_bytes(b"old,bytes\n")

    def boom(*a, **kw):
        raise OSError(f"failed at {where}")

    if where == "write":
        real = os.fdopen

        class Broken:
            def __init__(self, f):
                self.f = f

            def __enter__(self):
                return self

            def __exit__(self, *a):
                self.f.close()

            def write(self, data):
                boom()

        monkeypatch.setattr(os, "fdopen", lambda fd, mode: Broken(real(fd, mode)))
    else:
        monkeypatch.setattr(os, where, boom)
    with pytest.raises(OSError, match=f"failed at {where}"):
        _io.atomic_bytes(b"new", p)
    assert p.read_bytes() == b"old,bytes\n"
    assert sorted(f.name for f in tmp_path.iterdir()) == ["f.csv"]


def test_a_staged_folder_appears_whole_or_not_at_all(tmp_path):
    dest = tmp_path / "out"
    with _io.staged_folder(dest) as d:
        (d / "a.txt").write_text("a")
        assert not dest.exists()
    assert (dest / "a.txt").read_text() == "a"
    with pytest.raises(ValueError, match="not an empty folder"):
        with _io.staged_folder(dest):
            pass
    other = tmp_path / "other"
    with pytest.raises(RuntimeError), _io.staged_folder(other) as d:
        (d / "half.txt").write_text("x")
        raise RuntimeError("stopped")
    assert not other.exists()
    assert sorted(f.name for f in tmp_path.iterdir()) == ["out"]
    empty = tmp_path / "empty"
    empty.mkdir()
    with _io.staged_folder(empty) as d:
        (d / "b.txt").write_text("b")
    assert (empty / "b.txt").read_text() == "b"


def test_an_empty_folder_is_made_again_when_the_final_move_fails(tmp_path, monkeypatch):
    dest = tmp_path / "out"
    dest.mkdir()
    real = os.replace

    def boom(a, b):
        if Path(b) == dest:
            raise OSError("move failed")
        return real(a, b)

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="move failed"), _io.staged_folder(dest) as d:
        (d / "a.txt").write_text("a")
    assert dest.is_dir() and not any(dest.iterdir())
    assert sorted(f.name for f in tmp_path.iterdir()) == ["out"]


def test_the_lock_wait_honours_the_timeout_in_all(tmp_path):
    # Another process holds the lock; a thread here waits on it, so this call first waits for
    # that thread and then for the process. The two waits share one timeout.
    import subprocess
    import sys
    import threading
    import time
    p = tmp_path / "f.csv"
    ready = tmp_path / "ready"
    holder = subprocess.Popen([sys.executable, "-c",
                               "import sys, time, pathlib\n"
                               "from drosomark._io import file_lock\n"
                               "with file_lock(sys.argv[1]):\n"
                               "    pathlib.Path(sys.argv[2]).write_text('x')\n"
                               "    time.sleep(20)\n", str(p), str(ready)])
    try:
        for _ in range(500):
            if ready.exists():
                break
            time.sleep(0.01)
        assert ready.exists()

        def wait_in_thread():
            try:
                with _io.file_lock(p, timeout_s=0.6):
                    pass
            except TimeoutError:
                pass

        t = threading.Thread(target=wait_in_thread)
        t.start()
        time.sleep(0.1)
        t0 = time.monotonic()
        with pytest.raises(TimeoutError), _io.file_lock(p, timeout_s=0.6):
            pass
        waited = time.monotonic() - t0
        t.join(10)
    finally:
        holder.kill()
        holder.wait()
    assert waited < 0.9, f"waited {waited:.2f} s for a 0.6 s timeout"
