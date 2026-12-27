"""list_sessions() must never block on a hung PTY child's close during prune.

Regression for the 2026-12-27 gateway outage: ``_prune_if_needed`` released a
finished session's PTY handle (``pty.close()``) while holding the registry
``_lock``. A child that ignores SIGKILL makes ``close()`` block, so the registry
lock was held across a blocking syscall and every reader that takes it —
``list_sessions()`` (called by status bars and the gateway liveness scan)
included — stalled, wedging the event loop.

The fix returns the dropped sessions from ``_prune_if_needed`` so ``_track_started``
releases their handles AFTER dropping the lock. This test holds the close and
proves ``list_sessions()`` still returns.
"""

import threading
import time
from types import SimpleNamespace

from terminal_backends.process_registry import ProcessRegistry, ProcessSession


def test_list_sessions_not_blocked_by_hung_pty_prune():
    registry = ProcessRegistry()
    # Never touch the live profile's processes.json.
    registry._write_checkpoint = lambda extra_entries=None: None  # type: ignore[method-assign]

    # A finished session whose PTY child is hung: close() blocks until the
    # test releases it, standing in for a child that ignores SIGKILL.
    close_entered = threading.Event()
    allow_close = threading.Event()

    def hung_close():
        close_entered.set()
        assert allow_close.wait(timeout=10), "test never released the hung PTY close"

    hung = ProcessSession(
        id="proc_hung_pty",
        command="hung-pty",
        task_id="hung-task",
        owner_task_id="hung-owner",
        session_key="hung-session",
        started_at=time.time() - 10 ** 6,  # long past FINISHED_TTL_SECONDS
        exited=True,
        _pty=SimpleNamespace(close=hung_close),
    )
    registry._finished[hung.id] = hung

    # Registering a new session triggers _prune_if_needed() under _lock. The
    # prune must drop the hung session and release its PTY handle OUTSIDE the
    # lock — pre-fix it closed the PTY while holding _lock.
    new = ProcessSession(
        id="proc_new",
        command="new",
        task_id="new-task",
        owner_task_id="new-owner",
        session_key="new-session",
        started_at=time.time(),
    )

    def noop_reader(session):
        return None

    registrar = threading.Thread(
        target=registry._track_started,
        args=(new, noop_reader, "test-reader"),
        daemon=True,
    )
    registrar.start()
    try:
        assert close_entered.wait(timeout=5), "prune never reached the hung PTY close"

        # While the registrar is stuck inside the blocking PTY close, list_sessions
        # must still return: it needs _lock, which the prune must have released.
        result: dict = {}
        lister = threading.Thread(
            target=lambda: result.update(
                rows=registry.list_sessions(session_key="new-session")
            ),
            daemon=True,
        )
        lister.start()
        lister.join(timeout=2.0)
        assert not lister.is_alive(), "list_sessions blocked on a hung PTY child's close"
        assert [row["session_id"] for row in result["rows"]] == [new.id]
    finally:
        allow_close.set()
        registrar.join(timeout=5)
        assert not registrar.is_alive(), "registrar did not finish after the PTY close was released"
