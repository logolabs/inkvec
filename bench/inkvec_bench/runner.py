"""Runs the tracer and says what it cost: wall seconds, CPU seconds and peak memory.

A child's peak memory (`ru_maxrss`) counts from the peak of the process that started it, so a
tracer started by a scoring worker full of images would read as that worker. Each worker
therefore keeps one small helper process, this file, which starts its tracers one after the other.

    run([exe, picture, "-o", out], timeout=600) -> Cost

CPU seconds and memory need `os.wait4`; on Windows they are None.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Cost:
    code: int | None            # the exit status; None when stopped at the timeout
    wall: float                 # seconds
    cpu: float | None           # seconds, user and system, of every thread
    peak_mb: float | None       # largest resident set
    stderr: str                 # its last 300 characters

    @property
    def seconds(self) -> float:
        """What it cost, on the clock that a busy machine disturbs least: CPU time where known."""
        return self.wall if self.cpu is None else self.cpu


def _measure(args: list[str], timeout: float) -> list:
    """One command, run by the helper: the fields of `Cost`."""
    import tempfile
    import threading
    with tempfile.TemporaryFile() as err:
        t0 = time.perf_counter()
        p = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err)
        late = threading.Event()

        def stop() -> None:
            late.set()
            p.kill()

        clock = threading.Timer(timeout, stop)
        clock.start()
        cpu = peak = None
        if hasattr(os, "wait4"):
            _, status, used = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(status)
            cpu = used.ru_utime + used.ru_stime
            peak = used.ru_maxrss / (1 << 20 if sys.platform == "darwin" else 1 << 10)
        else:
            p.wait()
        wall = time.perf_counter() - t0
        clock.cancel()
        size = err.seek(0, os.SEEK_END)
        err.seek(max(0, size - 300))
        said = err.read().decode("utf-8", "replace")
    return [None if late.is_set() else p.returncode, wall, cpu, peak, said]


_helper: subprocess.Popen | None = None


def _stop_helper() -> None:
    if _helper is not None:
        with contextlib.suppress(OSError):
            _helper.stdin.close()
        _helper.wait()


def run(args: list[str], timeout: float) -> Cost:
    """Run one command to its end and measure it."""
    global _helper
    if _helper is None or _helper.poll() is not None:
        _helper = subprocess.Popen([sys.executable, "-I", "-S", os.path.abspath(__file__)],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                   encoding="utf-8")
        atexit.register(_stop_helper)
    _helper.stdin.write(json.dumps([args, timeout]) + "\n")
    _helper.stdin.flush()
    return Cost(*json.loads(_helper.stdout.readline()))


if __name__ == "__main__":
    for line in sys.stdin:
        print(json.dumps(_measure(*json.loads(line))), flush=True)
