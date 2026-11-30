"""Machine-wide cap on concurrent heavy jobs (C2, notes/compute/).

Each heavy job takes one of N slots (exclusive lock on /tmp/ib_slots/slot<i>) before starting and releases it on exit,
so separate drivers and experiments share one limit without being restructured. Disabled unless IB_MAX_JOBS is set.
"""
import fcntl
import os
import time
from contextlib import contextmanager
from pathlib import Path

SLOT_DIR = Path("/tmp/ib_slots")


@contextmanager
def job_slot(poll_s: float = 2.0):
    n = int(os.environ.get("IB_MAX_JOBS", "0"))
    if n <= 0:
        yield None
        return
    SLOT_DIR.mkdir(exist_ok=True)
    while True:
        for i in range(n):
            f = open(SLOT_DIR / f"slot{i}", "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                continue
            try:
                yield i
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
                f.close()
            return
        time.sleep(poll_s)
