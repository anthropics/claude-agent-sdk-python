"""Cancellation must never leave the CLI subprocess behind.

`close()` runs on the cancellation path (a cancelled `async with
ClaudeSDKClient()`, an expiring `move_on_after`, a failing task group). If the
cleanup awaits are cancellable, the terminate/kill escalation is skipped and the
child is left running -- an orphan that surfaces as `[claude] <defunct>` once
nothing is left to wait() on it.

Cancellation-scope tests run under both asyncio and trio. The raw
``asyncio.wait_for`` regression runs only under asyncio.
"""

import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import anyio
import pytest

from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient
from claude_agent_sdk._internal.transport.subprocess_cli import (
    _ACTIVE_CHILDREN,
    SubprocessCLITransport,
)

pytestmark = pytest.mark.anyio

# Only the tests that spawn the shebang-based fake CLI or read process state via
# `ps` are POSIX-only. The pure-mock bookkeeping test runs everywhere.
posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="spawns a shebang script / reads `ps` state"
)

# A stand-in `claude` CLI: answers `-v`, replies to control requests so
# connect() completes, and exits on stdin EOF.
FAKE_CLI = textwrap.dedent(
    """
    #!/usr/bin/env python3
    import json, sys

    if "-v" in sys.argv or "--version" in sys.argv:
        print("2.0.0 (Claude Code)")
        sys.exit(0)

    print(json.dumps({"type": "system", "subtype": "init", "session_id": "s",
                      "model": "m", "cwd": ".", "tools": [], "mcp_servers": [],
                      "permissionMode": "default", "apiKeySource": "none"}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("type") == "control_request":
            print(json.dumps({"type": "control_response",
                              "response": {"subtype": "success",
                                           "request_id": msg["request_id"],
                                           "response": {}}}), flush=True)
    """
).lstrip()


@pytest.fixture
def restore_active_children() -> Iterator[None]:
    """Keep a test's leftovers out of the module-global _ACTIVE_CHILDREN, even
    when the test fails partway through."""
    before = set(_ACTIVE_CHILDREN)
    try:
        yield
    finally:
        for extra in _ACTIVE_CHILDREN - before:
            _ACTIVE_CHILDREN.discard(extra)


def _write_fake_cli(tmp_path: Path) -> Path:
    script = tmp_path / "fake_claude.py"
    script.write_text(FAKE_CLI)
    script.chmod(0o755)
    return script


def _process_state(pid: int) -> str:
    """'gone', 'zombie', or 'alive'."""
    out = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    ).stdout.strip()
    if not out:
        return "gone"
    return "zombie" if out.startswith("Z") else "alive"


@posix_only
async def test_close_under_cancellation_still_reaps_child(tmp_path: Path) -> None:
    """close() called with the surrounding scope already cancelled must still
    shut the child down; without shielding, the first await bails out."""
    transport = SubprocessCLITransport(
        prompt="hi",
        options=ClaudeAgentOptions(cli_path=str(_write_fake_cli(tmp_path))),
    )
    await transport.connect()
    process = transport._process
    assert process is not None
    pid = process.pid

    with patch.object(
        transport, "_close_impl", wraps=transport._close_impl
    ) as close_impl:
        with anyio.CancelScope() as scope:
            scope.cancel()  # every await inside close() would raise
            await transport.close()

    close_impl.assert_awaited_once()
    assert process.returncode is not None
    assert _process_state(pid) == "gone"
    assert process not in _ACTIVE_CHILDREN


@posix_only
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_asyncio_timeout_still_reaps_child(tmp_path: Path) -> None:
    script = _write_fake_cli(tmp_path)
    script.write_text(FAKE_CLI + "\nimport time; time.sleep(60)\n")
    transport = SubprocessCLITransport(
        prompt="hi",
        options=ClaudeAgentOptions(cli_path=str(script)),
    )
    await transport.connect()
    process = transport._process
    assert process is not None

    try:
        with (
            patch.object(
                transport, "_close_impl", wraps=transport._close_impl
            ) as close_impl,
            pytest.raises(TimeoutError),
        ):
            await asyncio.wait_for(transport.close(), timeout=0.05)
        close_impl.assert_awaited_once()
        assert process.returncode == -signal.SIGTERM
        assert _process_state(process.pid) == "gone"
        assert process not in _ACTIVE_CHILDREN
    finally:
        await transport.close()


@posix_only
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_repeated_asyncio_cancellation_still_reaps_child(
    tmp_path: Path,
) -> None:
    script = _write_fake_cli(tmp_path)
    script.write_text(FAKE_CLI + "\nimport time; time.sleep(60)\n")
    transport = SubprocessCLITransport(
        prompt="hi",
        options=ClaudeAgentOptions(cli_path=str(script)),
    )
    await transport.connect()
    process = transport._process
    assert process is not None

    with patch.object(
        transport, "_close_impl", wraps=transport._close_impl
    ) as close_impl:
        close_task: asyncio.Task[None] = asyncio.create_task(transport.close())
        while close_impl.await_count == 0:
            await anyio.sleep(0)
        deadline = anyio.current_time() + 7
        try:
            while not close_task.done() and anyio.current_time() < deadline:
                close_task.cancel()
                await anyio.sleep(0.02)
            assert close_task.done(), (
                f"_close_impl restarted {close_impl.await_count} times"
            )
            with pytest.raises(asyncio.CancelledError):
                await close_task
        finally:
            if not close_task.done():
                with suppress(asyncio.CancelledError):
                    await close_task

    close_impl.assert_awaited_once()
    assert process.returncode == -signal.SIGTERM
    assert _process_state(process.pid) == "gone"
    assert process not in _ACTIVE_CHILDREN


@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_cleanup_failure_does_not_swallow_asyncio_cancellation() -> None:
    transport = SubprocessCLITransport(
        prompt="hi",
        options=ClaudeAgentOptions(cli_path="/usr/bin/claude"),
    )
    cleanup_started = asyncio.Event()
    fail_cleanup = asyncio.Event()
    cleanup_error = RuntimeError("cleanup failed")

    async def failing_close() -> None:
        cleanup_started.set()
        await fail_cleanup.wait()
        raise cleanup_error

    with patch.object(
        transport, "_close_impl", side_effect=failing_close
    ) as close_impl:
        close_task: asyncio.Task[None] = asyncio.create_task(transport.close())
        await cleanup_started.wait()
        close_task.cancel()
        await anyio.sleep(0)
        assert not close_task.done()
        fail_cleanup.set()
        with pytest.raises(asyncio.CancelledError) as raised:
            await close_task
    close_impl.assert_awaited_once()
    assert raised.value.__cause__ is cleanup_error


@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_cleanup_failure_does_not_break_asyncio_timeout() -> None:
    transport = SubprocessCLITransport(
        prompt="hi",
        options=ClaudeAgentOptions(cli_path="/usr/bin/claude"),
    )
    cleanup_started = asyncio.Event()
    fail_cleanup = asyncio.Event()
    cleanup_error = RuntimeError("cleanup failed")

    async def failing_close() -> None:
        cleanup_started.set()
        await fail_cleanup.wait()
        raise cleanup_error

    async def release_cleanup() -> None:
        await cleanup_started.wait()
        await anyio.sleep(0.05)
        fail_cleanup.set()

    release_task = asyncio.create_task(release_cleanup())
    try:
        with (
            patch.object(transport, "_close_impl", side_effect=failing_close),
            pytest.raises(TimeoutError) as raised,
        ):
            await asyncio.wait_for(transport.close(), timeout=0.01)
    finally:
        await release_task
    assert isinstance(raised.value.__cause__, asyncio.CancelledError)
    assert raised.value.__cause__.__cause__ is cleanup_error


@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_cleanup_failure_surfaces_without_cancellation() -> None:
    transport = SubprocessCLITransport(
        prompt="hi",
        options=ClaudeAgentOptions(cli_path="/usr/bin/claude"),
    )

    with (
        patch.object(
            transport,
            "_close_impl",
            side_effect=RuntimeError("cleanup failed"),
        ),
        pytest.raises(RuntimeError, match="cleanup failed"),
    ):
        await transport.close()


@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_cancelled_cleanup_task_does_not_replace_caller_cancellation() -> None:
    """A cancelled cleanup task must not replace the caller's cancellation."""
    transport = SubprocessCLITransport(
        prompt="hi",
        options=ClaudeAgentOptions(cli_path="/usr/bin/claude"),
    )
    cleanup_started = asyncio.Event()
    cleanup_tasks: list[asyncio.Task[None]] = []

    async def stuck_close() -> None:
        task = asyncio.current_task()
        assert task is not None
        cleanup_tasks.append(task)
        cleanup_started.set()
        await asyncio.Event().wait()

    async def close_and_catch() -> asyncio.CancelledError | None:
        try:
            await transport.close()
        except asyncio.CancelledError as exc:
            return exc
        return None

    with patch.object(transport, "_close_impl", side_effect=stuck_close):
        close_task = asyncio.create_task(close_and_catch())
        await cleanup_started.wait()
        close_task.cancel("caller")
        await anyio.sleep(0)
        cleanup_tasks[0].cancel("cleanup")
        raised = await close_task

    assert cleanup_tasks[0].cancelled()
    assert raised is not None
    assert raised.args == ("caller",)


@posix_only
async def test_cancelled_client_context_leaves_no_child(tmp_path: Path) -> None:
    """A cancelled `async with ClaudeSDKClient()` must not leak the CLI child."""
    pid = -1
    # No wall-clock deadline: connect() has provably completed by the time we
    # cancel, so a slow/loaded runner cannot make this flake. The cancellation
    # is still delivered while __aexit__ runs, which is the path under test.
    with anyio.CancelScope() as scope:
        options = ClaudeAgentOptions(cli_path=str(_write_fake_cli(tmp_path)))
        async with ClaudeSDKClient(options=options) as client:
            transport = client._transport
            assert isinstance(transport, SubprocessCLITransport)
            assert transport._process is not None
            pid = transport._process.pid
            scope.cancel()
            await anyio.sleep(30)  # raises immediately; __aexit__ runs cancelled

    assert scope.cancelled_caught
    assert pid > 0
    assert _process_state(pid) == "gone"


async def test_still_running_child_stays_tracked_for_atexit_reaper(
    restore_active_children: None,
) -> None:
    """If close() cannot reap the child, it must stay in _ACTIVE_CHILDREN so the
    atexit reaper still gets a chance to signal it, rather than being silently
    forgotten."""
    with patch("anyio.open_process") as mock_exec:
        process = MagicMock()
        process.returncode = None  # never exits, even after SIGKILL
        process.terminate = MagicMock()
        process.kill = MagicMock()
        process.stdout = MagicMock()
        process.stderr = MagicMock()
        process.stdin = MagicMock(aclose=AsyncMock())
        process.wait = AsyncMock()

        mock_exec.return_value = process

        transport = SubprocessCLITransport(
            prompt="hi", options=ClaudeAgentOptions(cli_path="/usr/bin/claude")
        )
        await transport.connect()
        assert process in _ACTIVE_CHILDREN

        with patch("anyio.fail_after", side_effect=TimeoutError):
            await transport.close()

        process.terminate.assert_called_once()
        process.kill.assert_called_once()
        assert process in _ACTIVE_CHILDREN


async def test_warns_once_when_it_has_to_stop_a_running_cli(
    restore_active_children: None, caplog: pytest.LogCaptureFixture
) -> None:
    """A CLI still running after the grace period is about to lose its work,
    and nothing else reports that (the exit status is never read)."""
    with patch("anyio.open_process") as mock_exec:
        process = MagicMock()
        process.pid = 4242
        process.returncode = None  # never exits, even after SIGKILL
        process.terminate = MagicMock()
        process.kill = MagicMock()
        process.stdout = MagicMock()
        process.stderr = MagicMock()
        process.stdin = MagicMock(aclose=AsyncMock())
        process.wait = AsyncMock()

        mock_exec.return_value = process

        transport = SubprocessCLITransport(
            prompt="hi", options=ClaudeAgentOptions(cli_path="/usr/bin/claude")
        )
        await transport.connect()

        with (
            patch("anyio.fail_after", side_effect=TimeoutError),
            caplog.at_level(logging.WARNING),
        ):
            await transport.close()

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert warnings[0].getMessage() == (
        "Claude Code (pid 4242) was still running 5 seconds after its input was "
        "closed, so the SDK stopped it. Any unfinished work was lost, such as a "
        "reply in progress, a sub-agent or a background shell command. To let "
        "background sub-agents finish, read query() to the end, or set "
        "ClaudeAgentOptions(wait_for_background_agents=True) and read "
        "ClaudeSDKClient.receive_response() to the end before disconnecting."
    )
    process.terminate.assert_called_once()


async def test_no_warning_when_the_cli_exited_but_a_pipe_is_still_open(
    restore_active_children: None, caplog: pytest.LogCaptureFixture
) -> None:
    """wait() can time out on a pipe that a child of the CLI still holds open."""
    with patch("anyio.open_process") as mock_exec:
        process = MagicMock()
        process.returncode = None
        process.stdout = MagicMock()
        process.stderr = MagicMock()
        process.stdin = MagicMock(aclose=AsyncMock())
        process.wait = AsyncMock()

        mock_exec.return_value = process

        transport = SubprocessCLITransport(
            prompt="hi", options=ClaudeAgentOptions(cli_path="/usr/bin/claude")
        )
        await transport.connect()

        def exits_then_times_out(_: float) -> None:
            process.returncode = 0
            raise TimeoutError

        with (
            patch("anyio.fail_after", side_effect=exits_then_times_out),
            caplog.at_level(logging.WARNING),
        ):
            await transport.close()

    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


@posix_only
async def test_no_warning_when_the_cli_exits_on_its_own(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    transport = SubprocessCLITransport(
        prompt="hi",
        options=ClaudeAgentOptions(cli_path=str(_write_fake_cli(tmp_path))),
    )
    await transport.connect()
    process = transport._process
    assert process is not None
    with caplog.at_level(logging.WARNING):
        await transport.close()
    assert process.returncode == 0
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


@posix_only
async def test_reaped_child_is_untracked(tmp_path: Path) -> None:
    """The normal path still drops the child from _ACTIVE_CHILDREN."""
    transport = SubprocessCLITransport(
        prompt="hi",
        options=ClaudeAgentOptions(cli_path=str(_write_fake_cli(tmp_path))),
    )
    await transport.connect()
    process = transport._process
    assert process is not None
    await transport.close()
    assert process.returncode is not None
    assert process not in _ACTIVE_CHILDREN


@posix_only
def test_fake_cli_speaks_the_protocol(tmp_path: Path) -> None:
    """Guard the fixture itself: a broken fake CLI would make the tests above
    pass for the wrong reason."""
    script = _write_fake_cli(tmp_path)
    out = subprocess.run(
        [str(script), "-v"], capture_output=True, text=True, check=True
    ).stdout
    assert out.startswith("2.0.0")

    proc = subprocess.run(
        [str(script)],
        input=json.dumps({"type": "control_request", "request_id": "1"}) + "\n",
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ},
    )
    lines = [json.loads(line) for line in proc.stdout.splitlines()]
    assert lines[0]["subtype"] == "init"
    assert lines[1]["response"]["request_id"] == "1"
