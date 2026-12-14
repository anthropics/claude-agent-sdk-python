"""A raw asyncio cancellation while a session is closing must not leave the CLI running.

An anyio shield doesn't hold back ``task.cancel()`` or ``asyncio.wait_for()`` firing.
Other cancellations are covered by test_close_cancellation.py.
"""

import asyncio
import gc
import os
import signal
import sys
import tempfile
import textwrap
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import suppress
from pathlib import Path
from typing import Any

import pytest
from anyio.abc import Process

from claude_agent_sdk import (
    ClaudeAgentOptions,
    ClaudeSDKClient,
    InMemorySessionStore,
    Message,
    query,
)
from claude_agent_sdk._internal.session_store import project_key_for_directory
from claude_agent_sdk._internal.transport.subprocess_cli import (
    _ACTIVE_CHILDREN,
    SubprocessCLITransport,
)

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.parametrize("anyio_backend", ["asyncio"]),
    pytest.mark.skipif(sys.platform == "win32", reason="spawns a shebang script"),
]


def _options(
    tmp_path: Path, at_start: str = "", work: float = 60
) -> ClaudeAgentOptions:
    """Options for a CLI that keeps working for `work` seconds after its input ends, as
    Claude Code does in the middle of a turn."""
    script = tmp_path / "claude"
    script.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import json, signal, sys, time
            {at_start}
            for line in sys.stdin:
                message = json.loads(line)
                if message["type"] == "control_request":
                    response = {{"subtype": "success", "response": {{}},
                                "request_id": message["request_id"]}}
                    print(json.dumps({{"type": "control_response",
                                      "response": response}}), flush=True)
                elif message["type"] == "user":
                    print(json.dumps({{"type": "assistant", "message": {{
                        "role": "assistant", "model": "m", "content": []}}}}),
                        flush=True)
            time.sleep({work})
            """
        )
    )
    script.chmod(0o755)
    return ClaudeAgentOptions(cli_path=str(script))


async def _connected(options: ClaudeAgentOptions) -> tuple[ClaudeSDKClient, Process]:
    client = ClaudeSDKClient(options)
    await client.connect()
    transport = client._transport
    assert isinstance(transport, SubprocessCLITransport)
    assert transport._process is not None
    return client, transport._process


@pytest.fixture
def short_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    """For tests of a CLI that doesn't finish in time."""
    monkeypatch.setattr(f"{_SUBPROCESS_CLI}._EXIT_GRACE_SECONDS", 0.3)


@pytest.mark.parametrize("steps", [2, 4, 6, 8, 12])
async def test_a_cancelled_disconnect_lets_the_cli_finish(
    tmp_path: Path, steps: int
) -> None:
    """So that it can write the last message to the session file."""
    client, process = await _connected(_options(tmp_path, work=0.5))
    task = asyncio.ensure_future(client.disconnect())
    for _ in range(steps):
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert process.returncode == 0
    assert process not in _ACTIVE_CHILDREN


async def test_a_cancelled_disconnect_removes_a_resumed_sessions_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The folder holds a copy of the login."""
    options = _options(tmp_path, work=0.5)
    temp = await _resume_from_store(options, tmp_path, monkeypatch)
    client, process = await _connected(options)
    assert list(temp.iterdir())
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(client.disconnect(), 0.1)
    assert process.returncode == 0
    assert list(temp.iterdir()) == []


async def test_a_failed_disconnect_keeps_a_resumed_sessions_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An app closes its loop, and Python then frees its generator around the client.
    Claude Code may still run, so it must keep its login."""
    options = _options(tmp_path)
    temp = await _resume_from_store(options, tmp_path, monkeypatch)
    started: list[Process] = []

    async def chat() -> AsyncIterator[int]:
        async with ClaudeSDKClient(options) as client:
            assert isinstance(client._transport, SubprocessCLITransport)
            assert client._transport._process is not None
            started.append(client._transport._process)
            yield 1

    def read_one_and_close_loop() -> None:
        monkeypatch.setattr(sys, "unraisablehook", lambda _: None)
        loop = asyncio.new_event_loop()
        messages = chat()
        loop.run_until_complete(anext(messages))
        loop.close()
        del messages
        gc.collect()

    reader = threading.Thread(target=read_one_and_close_loop)
    reader.start()
    reader.join()
    try:
        os.kill(started[0].pid, 0)  # Still running.
        assert list(temp.iterdir())
    finally:
        os.kill(started[0].pid, signal.SIGKILL)


@pytest.mark.usefixtures("short_grace")
async def test_a_cancellation_after_the_warning_does_not_repeat_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    exit_slowly = (
        "signal.signal(signal.SIGTERM, lambda *_: time.sleep(1) or sys.exit(143))"
    )
    client, process = await _connected(_options(tmp_path, exit_slowly))
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(client.disconnect(), 0.6)
    assert process.returncode == 143
    assert caplog.text.count("was still running") == 1


@pytest.mark.usefixtures("short_grace")
@pytest.mark.parametrize("steps", [2, 4, 6, 8, 12])
async def test_cancelling_disconnect_stops_the_cli(tmp_path: Path, steps: int) -> None:
    """Wherever in the close the cancellation lands."""
    client, process = await _connected(_options(tmp_path))
    task = asyncio.ensure_future(client.disconnect())
    for _ in range(steps):
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert process.returncode == -signal.SIGTERM
    assert process not in _ACTIVE_CHILDREN


@pytest.mark.usefixtures("short_grace")
async def test_timeout_around_disconnect_stops_the_cli(tmp_path: Path) -> None:
    client, process = await _connected(_options(tmp_path))
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(client.disconnect(), 0.2)
    assert process.returncode == -signal.SIGTERM


@pytest.mark.usefixtures("short_grace")
async def test_more_cancellations_leave_the_cli_time_to_exit(tmp_path: Path) -> None:
    """An anyio scope around a task of the app's can cancel it at every step."""
    exit_slowly = (
        "signal.signal(signal.SIGTERM, lambda *_: time.sleep(0.3) or sys.exit(143))"
    )
    client, process = await _connected(_options(tmp_path, exit_slowly))
    task = asyncio.ensure_future(client.disconnect())
    await asyncio.sleep(0.1)
    while not task.done():
        task.cancel()
        await asyncio.sleep(0)
    assert await process.wait() == 143


@pytest.mark.usefixtures("short_grace")
async def test_cancelling_query_twice_stops_the_cli(tmp_path: Path) -> None:
    """The second cancellation lands while the first is closing the session."""

    async def read() -> None:
        async for _ in query(prompt="hi", options=_options(tmp_path)):
            pass

    before = set(_ACTIVE_CHILDREN)
    task = asyncio.ensure_future(read())
    while not (started := _ACTIVE_CHILDREN - before):
        await asyncio.sleep(0.01)
    (process,) = started
    await asyncio.sleep(0.5)
    for _ in range(2):
        task.cancel()
        await asyncio.sleep(0.2)
    with pytest.raises(asyncio.CancelledError):
        await task
    assert process.returncode == -signal.SIGTERM


@pytest.mark.parametrize("more_work", [False, True])
async def test_leaving_query_early_does_not_outlive_the_event_loop(
    tmp_path: Path, more_work: bool
) -> None:
    """As in a web app with an event loop for each request. If the app awaits anything
    after it leaves query(), asyncio.run() cancels the close while it waits for the
    CLI."""

    async def read_one(before: set[Process]) -> Process:
        async for _ in query(prompt="hi", options=_options(tmp_path, work=0.5)):
            break
        (process,) = _ACTIVE_CHILDREN - before
        if more_work:
            await asyncio.sleep(0.1)
        return process

    process = await asyncio.to_thread(asyncio.run, read_one(set(_ACTIVE_CHILDREN)))
    assert process.returncode == 0


async def _until_gone(process: Process) -> None:
    deadline = time.monotonic() + 10
    with suppress(ProcessLookupError):
        while time.monotonic() < deadline:
            os.kill(process.pid, 0)
            await asyncio.sleep(0.05)
        pytest.fail("The CLI is still running")


async def _until_empty(folder: Path) -> None:
    deadline = time.monotonic() + 10
    while list(folder.iterdir()) and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    assert list(folder.iterdir()) == []


async def _resume_from_store(
    options: ClaudeAgentOptions, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Resume from a session store, so that the SDK makes a folder with a copy of the
    login. Returns the folder it is made in."""
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    config = tmp_path / "config"
    config.mkdir()
    (config / ".credentials.json").write_text("{}")
    options.env = {"CLAUDE_CONFIG_DIR": str(config)}
    options.cwd = tmp_path
    options.session_store = InMemorySessionStore()
    options.resume = "550e8400-e29b-41d4-a716-446655440000"
    key = {"project_key": project_key_for_directory(tmp_path)}
    await options.session_store.append(
        {**key, "session_id": options.resume}, [{"type": "user", "uuid": "u1"}]
    )
    return temp


_LOOP_WATCH = "claude_agent_sdk._internal.transport._loop_watch"
_SUBPROCESS_CLI = "claude_agent_sdk._internal.transport.subprocess_cli"
_NO_WATCH = f"{_SUBPROCESS_CLI}.stop_when_loop_closes"


def _free_leftovers() -> None:
    """Free sessions that a test left behind with their event loop closed. Otherwise a
    later test frees them, and asyncio logs "Task was destroyed but it is pending!"
    there, which fails a test that expects no log."""
    errors: list[str] = []  # Only the text: the exception would keep the session.
    hook = sys.unraisablehook
    sys.unraisablehook = lambda u: errors.append(str(u.exc_value))

    def collect() -> None:
        # Freeing some objects lets others be freed, in the next pass.
        for _ in range(5):
            if not gc.collect():
                break

    try:
        # In a thread with no event loop, as in an app.
        collector = threading.Thread(target=collect)
        collector.start()
        collector.join()
    finally:
        sys.unraisablehook = hook
    # asyncio before 3.12 can't close the pipes of a process whose loop is closed.
    assert set(errors) <= {"Event loop is closed"}, "left by the previous test"


@pytest.fixture(autouse=True)
def _free_what_the_test_left() -> Iterator[None]:
    # Some of a test's objects are only let go after its fixtures have ended, so they
    # are freed before the next test, and after the last one.
    _free_leftovers()
    before = set(_ACTIVE_CHILDREN)
    threads = set(threading.enumerate())
    yield
    # The atexit reaper's set keeps a CLI that has exited, and its session, when nothing
    # saw it exit.
    left = set(_ACTIVE_CHILDREN) - before
    deadline = time.monotonic() + 2  # A CLI the test killed may take a moment.
    while left and time.monotonic() < deadline:
        for process in [p for p in left if _has_exited(p.pid)]:
            _ACTIVE_CHILDREN.discard(process)
            left.discard(process)
        if left:
            time.sleep(0.05)
    # Before Python 3.12, and wherever asyncio has no pidfds, it waits for each CLI in a
    # thread, which holds the CLI's transport until the thread ends. Before 3.12,
    # freeing the transport later, during another test, reports "Event loop is closed"
    # there.
    deadline = time.monotonic() + 2
    for thread in set(threading.enumerate()) - threads:
        if "waitpid" in thread.name:
            thread.join(max(0, deadline - time.monotonic()))
    if LOOP_WATCH_RUNS:  # It lets go of a CLI shortly after the CLI has exited.
        from claude_agent_sdk._internal.transport import _loop_watch

        deadline = time.monotonic() + 2
        while _loop_watch._waiting and time.monotonic() < deadline:
            time.sleep(0.05)


@pytest.fixture(autouse=True, scope="module")
def _free_what_the_last_test_left() -> Iterator[None]:
    yield
    _free_leftovers()


def _has_exited(pid: int) -> bool:
    """Without reaping it: asyncio may still be waiting for it."""
    if not hasattr(os, "waitid"):  # Not on every platform.
        try:
            os.kill(pid, 0)
        except ProcessLookupError:  # Reaped, as asyncio's thread does at once.
            return True
        except PermissionError:  # The pid now belongs to another user.
            return True
        return False
    try:
        flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
        return os.waitid(os.P_PID, pid, flags) is not None
    except ChildProcessError:  # Already reaped.
        return True


def _loop_watch_runs() -> bool:
    """Whether _loop_watch runs here. It needs pidfds: Linux only, and some Linux builds
    of Python lack os.pidfd_open, and some sandboxes refuse it."""
    if sys.platform != "linux":
        return False
    from claude_agent_sdk._internal.transport import _loop_watch

    if not _loop_watch._HAS_PIDFDS:
        return False
    try:
        os.close(os.pidfd_open(os.getpid()))
    except OSError:
        return False
    return True


LOOP_WATCH_RUNS = _loop_watch_runs()
needs_watch = pytest.mark.skipif(not LOOP_WATCH_RUNS, reason="needs the loop watch")


def _read_one_and_close_loop(options: ClaudeAgentOptions, how: str) -> Process:
    """What a synchronous web view does for each request, when the page is closed."""

    before = set(_ACTIVE_CHILDREN)
    loop = asyncio.new_event_loop()
    if how == "client":
        client = ClaudeSDKClient(options)
        loop.run_until_complete(client.connect())
    elif how == "task":  # A task of the app's is in `async for` when the loop closes.

        async def read() -> None:
            async for _ in query(prompt="hi", options=options):
                pass

        task = loop.create_task(read())
        for _ in range(200):
            if _ACTIVE_CHILDREN - before:
                break
            loop.run_until_complete(asyncio.sleep(0.05))
        loop.run_until_complete(asyncio.sleep(0.2))
        assert not task.done()
    elif how == "coroutine":  # Reads from a coroutine, as most apps do.
        messages = query(prompt="hi", options=options)

        async def first() -> Message:
            return await anext(messages)

        loop.run_until_complete(first())
    else:
        messages = query(prompt="hi", options=options)
        loop.run_until_complete(anext(messages))
    (process,) = _ACTIVE_CHILDREN - before
    loop.close()
    return process


@needs_watch
@pytest.mark.parametrize("how", ["query", "client"])
async def test_closing_the_event_loop_stops_the_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    monkeypatch.setattr(f"{_LOOP_WATCH}._GRACE_SECONDS", 0.3)
    stopped = tmp_path / "stopped"
    on_stop = f"signal.signal(signal.SIGTERM, lambda *_: open({str(stopped)!r}, 'w') and sys.exit())"
    options = _options(tmp_path, on_stop)
    process = await asyncio.to_thread(_read_one_and_close_loop, options, how)
    await _until_gone(process)
    assert stopped.exists()


@needs_watch
@pytest.mark.parametrize("how", ["query", "client", "task"])
@pytest.mark.parametrize("store", [False, True])
async def test_a_session_freed_after_its_loop_closed_prints_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str, store: bool
) -> None:
    """Its tasks are freed without a loop, and must not print a traceback."""
    monkeypatch.setattr(f"{_LOOP_WATCH}._GRACE_SECONDS", 0.1)
    unraisable: list[Any] = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)
    options = _options(tmp_path)
    if store:
        options.session_store = InMemorySessionStore()
    gc.disable()  # So that the session is freed below, and not in the test's loop.
    try:
        process = await asyncio.to_thread(_read_one_and_close_loop, options, how)
        await _until_gone(process)
        del process  # It refers to the session's tasks.
        await asyncio.sleep(0.3)  # The watch lets go of the CLI once it has exited.
        # In a thread with no event loop, as in an app. asyncio.to_thread() would pass
        # on what the test's loop set in contextvars.
        collect = threading.Thread(target=gc.collect)
        collect.start()
        collect.join()
    finally:
        gc.enable()
    assert [str(u.exc_value) for u in unraisable] == []


@needs_watch
@pytest.mark.parametrize("how", ["query", "coroutine", "client", "task"])
async def test_a_resumed_sessions_folder_goes_once_the_cli_has_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """The app closes its loop without closing the session, and Python frees it. The
    folder holds a copy of the login. The CLI would make the folder again if it were
    removed before the CLI exited."""
    monkeypatch.setattr(f"{_LOOP_WATCH}._GRACE_SECONDS", 1.5)
    options = _options(tmp_path)
    temp = await _resume_from_store(options, tmp_path, monkeypatch)
    process = await asyncio.to_thread(_read_one_and_close_loop, options, how)
    # In a thread with no event loop, as in an app.
    collect = threading.Thread(target=gc.collect)
    collect.start()
    collect.join()
    os.kill(process.pid, 0)  # Still running.
    assert list(temp.iterdir())
    await _until_gone(process)
    await _until_empty(temp)


@pytest.mark.parametrize("how", ["query", "coroutine", "client", "task"])
async def test_without_the_watch_a_resumed_sessions_folder_stays_while_the_cli_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """As on macOS and Windows, and on Linux builds of Python without os.pidfd_open.
    The app closes its loop without closing the session, and Python frees it. Nothing
    stops Claude Code there, so it must keep its login."""
    from claude_agent_sdk._internal.transport import subprocess_cli

    monkeypatch.setattr(_NO_WATCH, lambda *_: None, raising=False)
    at_exit: list[Any] = []
    monkeypatch.setattr(subprocess_cli, "_at_exit", at_exit)
    options = _options(tmp_path)
    temp = await _resume_from_store(options, tmp_path, monkeypatch)
    process = await asyncio.to_thread(_read_one_and_close_loop, options, how)
    try:
        # In a thread with no event loop, as in an app.
        collect = threading.Thread(target=gc.collect)
        collect.start()
        collect.join()
        await asyncio.sleep(0.3)
        os.kill(process.pid, 0)  # Still running.
        (folder,) = temp.iterdir()
        assert list(folder.rglob(".credentials.json"))
    finally:
        os.kill(process.pid, signal.SIGKILL)
    # Only here does Python free the session before it exits. A client's folder goes
    # only with disconnect(), as before.
    if how == "query":
        ((_, remove),) = at_exit
        remove()  # As Python does when it exits, once it has told the CLI to stop.
        assert list(temp.iterdir()) == []


async def _run_app_that_closes_its_loop(
    tmp_path: Path, how: str, after: str = ""
) -> Path:
    """Run an app, in a process of its own, that resumes a session from a session store
    and closes its loop without closing the session. Returns the folder that the
    session's folder was made in."""
    options = _options(tmp_path)
    temp = tmp_path / "temp"
    temp.mkdir()
    config = tmp_path / "config"
    config.mkdir()
    (config / ".credentials.json").write_text("{}")
    app = tmp_path / "app.py"
    app.write_text(
        textwrap.dedent(
            f"""\
            import asyncio, tempfile
            from claude_agent_sdk import (
                ClaudeAgentOptions, ClaudeSDKClient, InMemorySessionStore, query)
            from claude_agent_sdk._internal.session_store import (
                project_key_for_directory)
            tempfile.tempdir = {str(temp)!r}
            store = InMemorySessionStore()
            session_id = "550e8400-e29b-41d4-a716-446655440000"
            key = {{"project_key": project_key_for_directory({str(tmp_path)!r}),
                   "session_id": session_id}}
            asyncio.run(store.append(key, [{{"type": "user", "uuid": "u1"}}]))
            options = ClaudeAgentOptions(
                cli_path={str(options.cli_path)!r}, cwd={str(tmp_path)!r},
                env={{"CLAUDE_CONFIG_DIR": {str(config)!r}}},
                session_store=store, resume=session_id)
            loop = asyncio.new_event_loop()
            if {how!r} == "client":
                client = ClaudeSDKClient(options)
                loop.run_until_complete(client.connect())
            else:
                messages = query(prompt="hi", options=options)

                async def first():
                    return await anext(messages)

                loop.run_until_complete(
                    first() if {how!r} == "coroutine" else anext(messages))
            loop.close()
            """
        )
        + textwrap.dedent(after)
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    app_process = await asyncio.create_subprocess_exec(
        sys.executable, str(app), env=env
    )
    assert await app_process.wait() == 0
    return temp


@needs_watch
@pytest.mark.parametrize("how", ["query", "coroutine", "client"])
async def test_a_resumed_sessions_folder_goes_when_python_exits_first(
    tmp_path: Path, how: str
) -> None:
    """Python exits right after the app closed its loop, before the CLI has stopped."""
    temp = await _run_app_that_closes_its_loop(tmp_path, how)
    assert list(temp.iterdir()) == []


@needs_watch
async def test_a_forked_process_leaves_a_resumed_sessions_folder_alone(
    tmp_path: Path,
) -> None:
    """The app forks after it closed its loop, and the new process exits while the CLI
    still runs."""
    after = """
        import os, sys
        from claude_agent_sdk._internal.transport import _loop_watch
        assert _loop_watch._waiting
        child = os.fork()
        if not child:
            sys.exit()
        assert os.waitpid(child, 0)[1] == 0
        assert _loop_watch._waiting  # The CLI still runs.
        assert os.listdir(tempfile.tempdir)
    """
    temp = await _run_app_that_closes_its_loop(tmp_path, "client", after)
    assert list(temp.iterdir()) == []  # It goes when the app itself exits.


async def test_without_the_watch_a_resumed_sessions_folder_goes_once_the_cli_exited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The app reads one message and closes its loop, Claude Code ends, and Python
    frees the session. asyncio doesn't learn that Claude Code exited, but the operating
    system knows."""
    monkeypatch.setattr(_NO_WATCH, lambda *_: None, raising=False)
    options = _options(tmp_path, work=1)  # Its input ends at once.
    temp = await _resume_from_store(options, tmp_path, monkeypatch)
    held: list[Any] = []

    def read_one_and_close_loop() -> Process:
        before = set(_ACTIVE_CHILDREN)
        loop = asyncio.new_event_loop()
        held.append(query(prompt="hi", options=options))
        loop.run_until_complete(anext(held[0]))
        (process,) = _ACTIVE_CHILDREN - before
        loop.close()
        assert not _has_exited(process.pid)
        return process

    process = await asyncio.to_thread(read_one_and_close_loop)
    deadline = time.monotonic() + 10
    while not _has_exited(process.pid) and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    assert _has_exited(process.pid)
    assert list(temp.iterdir())

    def free_it() -> None:  # In a thread with no event loop, as in an app.
        held.clear()
        gc.collect()

    collect = threading.Thread(target=free_it)
    collect.start()
    collect.join()
    assert list(temp.iterdir()) == []


def _close_loop_while_starting(
    options: ClaudeAgentOptions, reached: threading.Event | None = None
) -> None:
    """The app closes its loop while connect() is still starting Claude Code: once
    `reached` is set (or after 10 seconds), or after 0.3 seconds if it is None."""

    async def read() -> None:
        async for _ in query(prompt="hi", options=options):
            pass

    loop = asyncio.new_event_loop()
    loop.create_task(read())
    if reached is None:
        loop.run_until_complete(asyncio.sleep(0.3))
    else:
        deadline = time.monotonic() + 10
        while not reached.is_set() and time.monotonic() < deadline:
            loop.run_until_complete(asyncio.sleep(0.01))
    loop.close()


@pytest.mark.skipif(
    sys.version_info < (3, 13),
    reason="before 3.13, Python doesn't run query()'s cleanup when it frees a task "
    "that was reading from it",
)
async def test_a_resumed_sessions_folder_goes_if_the_loop_closed_before_the_cli_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While the SDK looks for Claude Code. Nothing was started, so nothing needs the
    login."""
    options = _options(tmp_path)
    temp = await _resume_from_store(options, tmp_path, monkeypatch)
    cli_path = options.cli_path
    options.cli_path = None

    def find_cli(_: Any) -> str:
        time.sleep(1)
        return str(cli_path)

    monkeypatch.setattr(SubprocessCLITransport, "_find_cli", find_cli)
    before = set(_ACTIVE_CHILDREN)
    await asyncio.to_thread(_close_loop_while_starting, options)
    await asyncio.sleep(1)  # The search's thread holds the session until it ends.
    # In a thread with no event loop, as in an app.
    collect = threading.Thread(target=gc.collect)
    collect.start()
    collect.join()
    assert list(temp.iterdir()) == []
    assert set(_ACTIVE_CHILDREN) == before  # Nothing was started.


@pytest.mark.skipif(
    sys.version_info < (3, 13),
    reason="before 3.13, Python doesn't run query()'s cleanup when it frees a task "
    "that was reading from it",
)
async def test_a_resumed_sessions_folder_goes_at_exit_if_the_loop_closed_as_the_cli_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In the middle of anyio.open_process(), on a loop that doesn't kill what it
    started there (faked here on asyncio): Claude Code has started, but the SDK has
    no pid to watch. Claude Code has had no input, so its login may go when Python
    exits."""
    from claude_agent_sdk._internal.transport import subprocess_cli

    monkeypatch.setattr(subprocess_cli, "_open_process_kills_on_error", lambda: False)
    options = _options(tmp_path)
    temp = await _resume_from_store(options, tmp_path, monkeypatch)
    started: list[Process] = []
    open_process = subprocess_cli.anyio.open_process

    async def open_and_hang(*args: Any, **kwargs: Any) -> Process:
        started.append(await open_process(*args, **kwargs))
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    monkeypatch.setattr(subprocess_cli.anyio, "open_process", open_and_hang)
    at_exit: list[Any] = []
    monkeypatch.setattr(subprocess_cli, "_at_exit", at_exit)
    try:
        await asyncio.to_thread(_close_loop_while_starting, options)
        assert started
        collect = threading.Thread(target=gc.collect)
        collect.start()
        collect.join()
        assert list(temp.iterdir())
        ((_, remove),) = at_exit
        remove()  # As Python does when it exits.
        assert list(temp.iterdir()) == []
    finally:
        for process in started:
            process.kill()


@pytest.mark.skipif(
    sys.version_info < (3, 13),
    reason="before 3.13, Python doesn't run query()'s cleanup when it frees a task "
    "that was reading from it",
)
@pytest.mark.parametrize("started", [False, True])
async def test_a_resumed_sessions_folder_goes_if_the_loop_closed_in_open_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: bool
) -> None:
    """The loop closes inside anyio.open_process(): before Claude Code is started, or
    while asyncio connects the pipes of one it has just started, which asyncio then
    kills. Nothing is left running, so the folder goes when Python frees the session."""
    from asyncio import base_subprocess

    from claude_agent_sdk._internal.transport import subprocess_cli

    options = _options(tmp_path)
    temp = await _resume_from_store(options, tmp_path, monkeypatch)
    pids: list[int] = []
    reached = threading.Event()

    async def never_connect(transport: Any, waiter: Any) -> None:
        pids.append(transport.get_pid())
        reached.set()
        await asyncio.Event().wait()

    open_process = subprocess_cli.anyio.open_process

    async def hang_before_the_start(*args: Any, **kwargs: Any) -> Process:
        reached.set()
        await asyncio.Event().wait()
        return await open_process(*args, **kwargs)

    if started:
        monkeypatch.setattr(
            base_subprocess.BaseSubprocessTransport, "_connect_pipes", never_connect
        )
    else:
        monkeypatch.setattr(subprocess_cli.anyio, "open_process", hang_before_the_start)
    at_exit: list[Any] = []
    monkeypatch.setattr(subprocess_cli, "_at_exit", at_exit)
    try:
        await asyncio.to_thread(_close_loop_while_starting, options, reached)
        assert reached.is_set()
        assert len(pids) == started
        # In a thread with no event loop, as in an app.
        collect = threading.Thread(target=gc.collect)
        collect.start()
        collect.join()
        assert list(temp.iterdir()) == []
        assert at_exit == []
        deadline = time.monotonic() + 5
        while not all(map(_has_exited, pids)) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert all(map(_has_exited, pids))
    finally:
        for pid in pids:
            if not _has_exited(pid):
                os.kill(pid, signal.SIGKILL)
            # asyncio's thread may have reaped it. With a pidfd, nothing else will,
            # because the loop is closed.
            with suppress(ChildProcessError):
                os.waitpid(pid, 0)


@pytest.mark.parametrize("store", [False, True])
@pytest.mark.parametrize("in_loop", [True, False])
async def test_a_session_freed_in_another_loop_does_not_make_it_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: bool, in_loop: bool
) -> None:
    """As in a web app that keeps a chat in an object that refers to itself. Python
    frees it later, while another person's request runs."""
    unraisable: list[Any] = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)
    options = _options(tmp_path)
    if store:
        temp = await _resume_from_store(options, tmp_path, monkeypatch)
    else:
        temp = tmp_path / "temp"
        temp.mkdir()
    held: list[Any] = []

    def read_one_and_close_loop() -> Process:
        before = set(_ACTIVE_CHILDREN)
        loop = asyncio.new_event_loop()
        held.append(query(prompt="hi", options=options))
        loop.run_until_complete(anext(held[0]))
        (process,) = _ACTIVE_CHILDREN - before
        loop.close()
        return process

    def free_it() -> None:
        held.clear()
        gc.collect()

    async def in_another_loop() -> None:
        free_it()

    def another_request() -> float:
        start = time.monotonic()
        if in_loop:
            asyncio.run(in_another_loop())
        else:
            free_it()
        return time.monotonic() - start

    process = await asyncio.to_thread(read_one_and_close_loop)
    try:
        assert not store or list(temp.iterdir())
        assert await asyncio.to_thread(another_request) < 2
        assert [str(u.exc_value) for u in unraisable] == []
        # Claude Code still runs, so the folder with its login stays.
        assert not store or list(temp.iterdir())
    finally:
        process.kill()
    if LOOP_WATCH_RUNS:  # It removes the folder once Claude Code has exited.
        await _until_empty(temp)


def _aclose_in_another_loop(messages: Any) -> bool:
    """In a thread of its own, so that a hang fails the test."""
    errors: list[BaseException] = []

    def close() -> None:
        try:
            asyncio.run(messages.aclose())
        except BaseException as error:
            errors.append(error)

    closer = threading.Thread(target=close, daemon=True)
    closer.start()
    closer.join(2)
    assert errors == []
    return not closer.is_alive()


async def _first(messages: Any) -> Any:
    return await anext(messages)


async def test_aclose_from_another_loop_returns(tmp_path: Path) -> None:
    """While the session's loop is open and idle."""
    loop = asyncio.new_event_loop()
    before = set(_ACTIVE_CHILDREN)
    messages = query(prompt="hi", options=_options(tmp_path))
    await asyncio.to_thread(loop.run_until_complete, _first(messages))
    (process,) = _ACTIVE_CHILDREN - before
    try:
        assert await asyncio.to_thread(_aclose_in_another_loop, messages)
    finally:
        process.kill()
        # The session's loop closes the session's generators once it runs again.
        await asyncio.to_thread(loop.run_until_complete, asyncio.sleep(0.1))
        loop.close()


async def test_aclose_from_another_loop_while_the_first_runs(tmp_path: Path) -> None:
    """As in an app that runs all its sessions on one loop in a thread of its own."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    before = set(_ACTIVE_CHILDREN)
    # The CLI exits only once its input is closed.
    messages = query(prompt="hi", options=_options(tmp_path, work=0.1))
    try:
        await asyncio.wrap_future(
            asyncio.run_coroutine_threadsafe(_first(messages), loop)
        )
        (process,) = _ACTIVE_CHILDREN - before
        assert await asyncio.to_thread(_aclose_in_another_loop, messages)
        await _until_gone(process)  # The first loop closed the session.
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(5)
        if not thread.is_alive():
            loop.close()


@needs_watch
async def test_closing_the_event_loop_after_the_cli_exited_lets_go_of_it(
    tmp_path: Path,
) -> None:
    """As when a web view stops reading at the result, and Claude Code then exits."""

    def exit_and_close_loop() -> Process:
        before = set(_ACTIVE_CHILDREN)
        loop = asyncio.new_event_loop()
        messages = query(prompt="hi", options=_options(tmp_path))
        loop.run_until_complete(anext(messages))
        (process,) = _ACTIVE_CHILDREN - before
        process.kill()
        with suppress(ChildProcessError):  # Python 3.10 and 3.11 reap it in a thread.
            os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)
        loop.close()
        return process

    process = await asyncio.to_thread(exit_and_close_loop)
    assert process not in _ACTIVE_CHILDREN
    from claude_agent_sdk._internal.transport import _loop_watch

    assert process not in _loop_watch._waiting.values()
    # So that asyncio doesn't kill the pid, which can be another process by then.
    popen = process._process._transport.get_extra_info("subprocess")  # type: ignore[attr-defined]
    assert popen.returncode == 0


async def test_shutdown_asyncgens_waits_after_the_app_closed_its_generator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """shutdown_asyncgens() then finds the session closing already. On macOS and
    Windows, nothing else stops the CLI once the loop is closed."""
    monkeypatch.setattr(_NO_WATCH, lambda *_: None, raising=False)
    options = _options(tmp_path, work=0.5)

    async def own() -> AsyncIterator[Message]:
        async for message in query(prompt="hi", options=options):
            yield message

    def close_own_generator_first() -> Process:
        before = set(_ACTIVE_CHILDREN)
        loop = asyncio.new_event_loop()
        messages = own()
        loop.run_until_complete(anext(messages))
        (process,) = _ACTIVE_CHILDREN - before
        loop.run_until_complete(messages.aclose())  # type: ignore[attr-defined]
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()
        return process

    process = await asyncio.to_thread(close_own_generator_first)
    assert process.returncode == 0


class _ShortTimerLoop(asyncio.SelectorEventLoop):
    """Like Qt's loop under qasync, which refuses timers longer than 24.8 days."""

    def call_at(self, when: float, *args: Any, **kwargs: Any) -> asyncio.TimerHandle:
        if when - self.time() > 24 * 24 * 3600:
            raise OverflowError("timer too long")
        return super().call_at(when, *args, **kwargs)


@needs_watch
async def test_a_loop_with_short_timers_still_stops_the_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(f"{_LOOP_WATCH}._GRACE_SECONDS", 0.3)
    monkeypatch.setattr(asyncio, "new_event_loop", _ShortTimerLoop)
    stopped = tmp_path / "stopped"
    on_stop = f"signal.signal(signal.SIGTERM, lambda *_: open({str(stopped)!r}, 'w') and sys.exit())"
    process = await asyncio.to_thread(
        _read_one_and_close_loop, _options(tmp_path, on_stop), "query"
    )
    await _until_gone(process)
    assert stopped.exists()


@needs_watch
async def test_a_loop_that_refuses_the_timer_still_starts_the_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The watch is only a backstop."""
    monkeypatch.setattr(f"{_LOOP_WATCH}._RENEW_SECONDS", 365 * 24 * 3600)
    loop = _ShortTimerLoop()
    before = set(_ACTIVE_CHILDREN)
    messages = query(prompt="hi", options=_options(tmp_path, work=0.1))
    await asyncio.to_thread(loop.run_until_complete, anext(messages))
    (process,) = _ACTIVE_CHILDREN - before
    await asyncio.to_thread(loop.run_until_complete, messages.aclose())  # type: ignore[attr-defined]
    loop.close()
    assert process.returncode == 0


@needs_watch
async def test_closing_the_event_loop_lets_the_cli_finish(tmp_path: Path) -> None:
    """So that it can write the last message to the session file."""
    finished = tmp_path / "finished"
    at_start = f"import atexit; atexit.register(lambda: open({str(finished)!r}, 'w'))"
    options = _options(tmp_path, at_start, work=0.5)
    process = await asyncio.to_thread(_read_one_and_close_loop, options, "query")
    await _until_gone(process)
    assert finished.exists()


@needs_watch
async def test_an_idle_event_loop_keeps_the_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A web view's loop doesn't run between two messages."""
    monkeypatch.setattr(f"{_LOOP_WATCH}._GRACE_SECONDS", 0.1)
    loop = asyncio.new_event_loop()
    before = set(_ACTIVE_CHILDREN)
    messages = query(prompt="hi", options=_options(tmp_path))
    await asyncio.to_thread(loop.run_until_complete, anext(messages))
    (process,) = _ACTIVE_CHILDREN - before
    await asyncio.sleep(0.5)
    assert process in _ACTIVE_CHILDREN
    process.kill()
    await asyncio.to_thread(loop.run_until_complete, messages.aclose())  # type: ignore[attr-defined]
    loop.close()
