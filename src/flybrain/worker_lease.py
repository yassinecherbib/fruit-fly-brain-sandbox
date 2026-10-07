"""Cross-process exclusion for local brain-loading workers and scientific CLIs."""
from __future__ import annotations

from functools import wraps
from pathlib import Path
import os


class BrainWorkerLease:
    def __init__(self, root: str | Path):
        self.path = Path(root) / "runs" / ".brain-worker.lock"
        self.handle = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+b")
        self.handle.seek(0, 2)
        if self.handle.tell() == 0:
            self.handle.write(b"0")
            self.handle.flush()
        self.handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.handle.close()
            self.handle = None
            raise RuntimeError("another brain worker is already active") from exc
        return self

    def __exit__(self, *args):
        if self.handle is not None:
            self.handle.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.handle, fcntl.LOCK_UN)
            finally:
                self.handle.close()
                self.handle = None


def brain_worker_busy(root: str | Path) -> bool:
    try:
        with BrainWorkerLease(root):
            return False
    except RuntimeError:
        return True


def exclusive_brain_worker(*, root: str | Path | None = None):
    def decorate(function):
        @wraps(function)
        def guarded(*args, **kwargs):
            with BrainWorkerLease(root if root is not None else args[0]):
                return function(*args, **kwargs)
        return guarded
    return decorate
