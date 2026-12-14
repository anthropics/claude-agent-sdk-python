"""Stops the CLI if its event loop is closed while the CLI is still running.

This happens in a web app with an event loop for each request, when a person closes the
page. The transport's close() can't run without a loop, so a thread does its work. Linux
only.
"""

import asyncio
import atexit
import contextvars
import logging
import os
import signal
import sys
import time
import weakref
from collections.abc import Callable
from contextlib import suppress
from threading import Thread
from typing import Any

from anyio.abc import Process
from sniffio import current_async_library

assert sys.platform == "linux"  # pidfds don't exist elsewhere.

logger = logging.getLogger(__name__)

# How long the CLI gets to finish, and then to exit after SIGTERM.
_GRACE_SECONDS = 5
# The watch is kept in a timer of the loop, renewed this often. Some loops refuse a
# longer timer, such as Qt's under qasync, which allows at most 24.8 days.
_RENEW_SECONDS = 3600

# Python built for an older Linux lacks some of these.
_HAS_PIDFDS = (
    hasattr(os, "pidfd_open")
    and hasattr(os, "P_PIDFD")
    and hasattr(signal, "pidfd_send_signal")
)

# CLIs whose loop was closed, by pidfd. Unlike a pid, a pidfd can't come to mean another
# process. asyncio kills a CLI when its `Process` is freed, so it is kept here.
_waiting: dict[int, Process] = {}
# The process that started each of them. A process that it forks has these entries too.
_owners: dict[int, int] = {}
# What to do once each of them has exited, such as removing a resumed session's folder.
_after_exit: dict[int, list[Callable[[], None]]] = {}


class _Watch:
    """Only a timer of the loop refers to this, and closing the loop drops its timers."""

    def __init__(
        self,
        process: Process,
        pidfd: int,
        on_loop_closed: Callable[[], None],
        after_exit: list[Callable[[], None]],
    ) -> None:
        self._process = process
        self._pidfd = pidfd
        self._on_loop_closed = on_loop_closed
        self._after_exit = after_exit
        self._loop = asyncio.get_running_loop()
        self._owner = os.getpid()

    def __del__(self) -> None:
        if os.getpid() != self._owner:
            return  # A forked process must leave its parent's CLI alone.
        if not self._loop.is_closed():
            os.close(self._pidfd)
            return
        _waiting[self._pidfd] = self._process
        _owners[self._pidfd] = self._owner
        _after_exit[self._pidfd] = self._after_exit
        self._on_loop_closed()
        if _has_exited(self._pidfd):
            _let_go(self._pidfd)
            return
        try:
            Thread(target=_stop, args=[self._pidfd], daemon=True).start()
        except RuntimeError:  # No thread can start, such as while Python exits.
            _stop_without_waiting(self._pidfd)


def stop_when_loop_closes(
    process: Process,
    on_loop_closed: Callable[[], None],
    after_exit: list[Callable[[], None]],
) -> Callable[[], None] | None:
    """Watch the running event loop, and return a function that ends the watch.

    If the loop is closed first, the functions in `after_exit` are called once the CLI
    has exited, including ones added later. Returns None if the loop isn't watched.
    """
    # trio always closes its sessions.
    if not _HAS_PIDFDS or current_async_library() != "asyncio":
        return None
    try:
        pidfd = os.pidfd_open(process.pid)
    except (OSError, TypeError):  # An old Linux or a sandbox, or a test's fake process.
        return None
    watch = _Watch(process, pidfd, on_loop_closed, after_exit)
    timer: list[weakref.ref[Any]] = []
    try:
        _keep(watch, timer)
    except Exception:
        # The watch is only a backstop, so the CLI starts without it. The watch is
        # freed, and closes its pidfd.
        logger.debug(
            "Not watching the event loop of pid %s", process.pid, exc_info=True
        )
        return None

    def end_watch() -> None:
        if timer and (handle := timer[0]()) is not None:
            handle.cancel()

    return end_watch


def _keep(watch: _Watch, timer: list[weakref.ref[Any]]) -> None:
    """Keep the watch in a timer of the running loop, renewed when it's due."""
    # An empty context, so that the timer doesn't keep the app's request alive.
    handle = asyncio.get_running_loop().call_later(
        _RENEW_SECONDS, _keep, watch, timer, context=contextvars.Context()
    )
    try:
        timer[:] = [weakref.ref(handle)]
    except TypeError:  # The loop's timers can't be referred to weakly.
        handle.cancel()
        raise


def _has_exited(pidfd: int) -> bool:
    """Also true for a process that isn't ours, which must not be stopped."""
    try:
        return os.waitid(os.P_PIDFD, pidfd, os.WEXITED | os.WNOHANG) is not None
    except OSError:
        return True


def _stop(pidfd: int) -> None:
    """Let the CLI finish, as close() does, and then stop it."""
    for signal_to_send in (None, signal.SIGTERM, signal.SIGKILL):
        if signal_to_send is signal.SIGTERM:
            logger.warning(
                "Claude Code (pid %s) was still running after its event loop was "
                "closed, so the SDK stopped it. To end a session yourself, call "
                "disconnect(), or aclose() on query(), before you close the loop.",
                _waiting[pidfd].pid,
            )
        if signal_to_send is not None:
            with suppress(OSError):
                signal.pidfd_send_signal(pidfd, signal_to_send)
        deadline = time.monotonic() + _GRACE_SECONDS
        while time.monotonic() < deadline:
            if _has_exited(pidfd):
                _let_go(pidfd)
                return
            time.sleep(0.1)
    _after_exit_calls(pidfd)  # SIGKILL didn't end it in time; remove the folder anyway.


def _let_go(pidfd: int) -> None:
    """Let go of a CLI that has exited, so that its session can be freed."""
    process: Any = _waiting.pop(pidfd)
    _owners.pop(pidfd, None)
    after_exit = _after_exit.pop(pidfd, [])  # Before the number can be reused.
    os.close(pidfd)
    # asyncio kills the pid of a process that it thinks is running when it frees it.
    # By then that can be another process. uvloop has no Popen.
    with suppress(AttributeError):
        transport = process._process._transport
        transport.get_extra_info("subprocess").returncode = 0
        # Before Python 3.13, asyncio also closes it then, which needs the loop, and
        # prints a traceback. Its pipes close without the loop.
        transport._closed = True
    _call_all(after_exit)


def _after_exit_calls(pidfd: int) -> None:
    """Call, once, the functions registered to run after the CLI exits."""
    _call_all(_after_exit.pop(pidfd, []))


def _call_all(calls: list[Callable[[], None]]) -> None:
    for call in calls:
        try:
            call()
        except Exception:
            logger.debug("Cleanup after a CLI's exit failed", exc_info=True)


def _stop_without_waiting(pidfd: int) -> None:
    """Stop the CLI as Python exits, and call what is registered for after its exit.

    They remove a resumed session's folder, which would otherwise stay for good. The
    CLI may make it again as it exits, but without the copy of the login.
    """
    if not _has_exited(pidfd):
        with suppress(OSError):
            signal.pidfd_send_signal(pidfd, signal.SIGTERM)
    _after_exit_calls(pidfd)


@atexit.register
def _stop_at_exit() -> None:
    for pidfd in list(_waiting):
        # A forked process leaves them alone. One that has just exited has no entry.
        if _owners.get(pidfd) == os.getpid():
            _stop_without_waiting(pidfd)
