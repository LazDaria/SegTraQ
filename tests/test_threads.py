import os

from segtraq._threads import available_cores, pinned_threads


def test_n_jobs_minus_one_without_sched_getaffinity(monkeypatch):
    """macOS and Windows have no os.sched_getaffinity; n_jobs=-1 then uses all cores."""
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)

    assert available_cores() == os.cpu_count()
    with pinned_threads(-1):
        pass
