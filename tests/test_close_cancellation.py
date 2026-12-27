"""Cancellation must never leave the CLI subprocess behind.

`close()` runs on the cancellation path (a cancelled `async with
ClaudeSDKClient()`, an expiring `move_on_after`, a failing task group). If the
cleanup awaits are cancellable, the terminate/kill escalation is skipped and the
child is left running -- an orphan that surfaces as `[claude] <defunct>` once
nothing is left to wait() on it.

The tests run under both asyncio and trio (``anyio_backend`` in conftest.py): the
leak reproduces on both. Those for asyncio's own cancellation run under asyncio.
"""

import asyncio
import json
import logging
import os
import subprocess
import sys
import textwrap
from collections.abc import Iterator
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

    with anyio.CancelScope() as scope:
        scope.cancel()  # every await inside close() would raise
        await transport.close()

    assert process.returncode is not None
    assert _process_state(pid) == "gone"
    assert process not in _ACTIVE_CHILDREN


@pytest.fixture
def busy_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ClaudeAgentOptions:
    """A CLI that goes on working after its input ends, and a short grace period."""
    monkeypatch.setattr(
        "claude_agent_sdk._internal.transport.subprocess_cli._EXIT_GRACE_SECONDS", 0.5
    )
    script = _write_fake_cli(tmp_path)
    script.write_text(FAKE_CLI + "import time; time.sleep(60)\n")
    return ClaudeAgentOptions(cli_path=str(script))


# The shield doesn't stop these cancellations: they don't come from an anyio scope.
@posix_only
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
@pytest.mark.parametrize("cancels", [1, 2])
async def test_raw_asyncio_cancel_still_stops_the_cli(
    busy_cli: ClaudeAgentOptions, cancels: int, restore_active_children: None
) -> None:
    client = ClaudeSDKClient(busy_cli)
    await client.connect()
    transport = client._transport
    assert isinstance(transport, SubprocessCLITransport)
    process = transport._process
    assert process is not None

    closing = asyncio.create_task(client.disconnect())
    for _ in range(cancels):
        await asyncio.sleep(0.2)
        closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing

    with anyio.fail_after(5):
        await process.wait()
    assert _process_state(process.pid) == "gone"


@posix_only
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_cancel_before_the_transport_closes_still_stops_the_cli(
    busy_cli: ClaudeAgentOptions,
) -> None:
    client = ClaudeSDKClient(busy_cli)
    await client.connect()
    transport = client._transport
    assert isinstance(transport, SubprocessCLITransport)
    process = transport._process
    assert process is not None and client._query is not None

    async def read() -> None:
        async for _ in client.receive_messages():
            pass

    reading = asyncio.create_task(read())
    await asyncio.sleep(0)
    client._query._transcript_mirror_batcher = MagicMock(
        close=AsyncMock(side_effect=asyncio.CancelledError), flush=AsyncMock()
    )
    with pytest.raises(asyncio.CancelledError):
        await client.disconnect()

    assert _process_state(process.pid) == "gone"
    with anyio.fail_after(5):
        await reading  # ends without an error


@posix_only
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_cancel_during_the_last_store_write(
    busy_cli: ClaudeAgentOptions,
) -> None:
    """The write still finishes, and then the message loop ends."""
    client = ClaudeSDKClient(busy_cli)
    await client.connect()
    assert client._query is not None

    async def read() -> None:
        async for _ in client.receive_messages():
            pass

    writing, written = asyncio.Event(), asyncio.Event()

    async def flush() -> None:
        writing.set()
        await asyncio.sleep(0.2)
        written.set()

    reading = asyncio.create_task(read())
    await asyncio.sleep(0)
    client._query._transcript_mirror_batcher = MagicMock(close=AsyncMock(), flush=flush)
    closing = asyncio.create_task(client.disconnect())
    await writing.wait()
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing

    with anyio.fail_after(5):
        await reading
    assert written.is_set()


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


@pytest.fixture
def chatty_exit(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A CLI that logs more than a pipe holds to stderr once its input ends,
    then still has work to do. Returns the lines its stderr callback gets."""
    script = (
        "import sys, time\n"
        "sys.stdin.read()\n"
        "for i in range(8000):\n"
        "    print(f'line {i}'.ljust(63, '.'), file=sys.stderr)\n"
        "sys.stderr.flush()\n"
        "time.sleep(0.3)\n"
        "print('bye', file=sys.stderr, flush=True)\n"
    )
    monkeypatch.setenv("CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK", "1")
    monkeypatch.setattr(
        SubprocessCLITransport,
        "_build_command",
        lambda self: [sys.executable, "-c", script],
    )
    return []


async def test_close_reads_stderr_until_the_cli_exits(
    chatty_exit: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    """Unread, a full stderr pipe blocks the CLI until it is stopped, and what it
    logs while shutting down never reaches the callback."""
    transport = SubprocessCLITransport(
        prompt="hi",
        options=ClaudeAgentOptions(cli_path=sys.executable, stderr=chatty_exit.append),
    )
    await transport.connect()
    process = transport._process
    assert process is not None
    with caplog.at_level(logging.WARNING):
        await transport.close()

    assert process.returncode == 0
    assert len(chatty_exit) == 8001
    assert chatty_exit[-1] == "bye"
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_raw_asyncio_cancel_still_reads_stderr_until_the_cli_exits(
    chatty_exit: list[str],
) -> None:
    transport = SubprocessCLITransport(
        prompt="hi",
        options=ClaudeAgentOptions(cli_path=sys.executable, stderr=chatty_exit.append),
    )
    await transport.connect()
    process, reader = transport._process, transport._stderr_task
    assert process is not None and reader is not None

    closing = asyncio.create_task(transport.close())
    await asyncio.sleep(0.05)
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing

    assert process.returncode == 0
    with anyio.fail_after(5):
        await reader.wait()


@pytest.mark.parametrize("anyio_backend", ["asyncio"])
@pytest.mark.parametrize("cancelled", [False, True])
async def test_close_stops_reading_stderr_that_a_child_holds_open(
    monkeypatch: pytest.MonkeyPatch, cancelled: bool
) -> None:
    """A process the CLI started can keep the pipe open after the CLI is gone."""
    script = (
        "import subprocess, sys\n"
        "sys.stdin.read()\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(8)'],\n"
        "                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)\n"
    )
    monkeypatch.setenv("CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK", "1")
    monkeypatch.setattr(
        SubprocessCLITransport,
        "_build_command",
        lambda self: [sys.executable, "-c", script],
    )
    # wait() can time out on that pipe too.
    monkeypatch.setattr(
        "claude_agent_sdk._internal.transport.subprocess_cli._EXIT_GRACE_SECONDS", 2
    )
    transport = SubprocessCLITransport(
        prompt="hi",
        options=ClaudeAgentOptions(cli_path=sys.executable, stderr=lambda _: None),
    )
    await transport.connect()
    reader = transport._stderr_task
    assert reader is not None

    closing = asyncio.create_task(transport.close())
    if cancelled:
        await asyncio.sleep(0.05)
        closing.cancel()
    with anyio.fail_after(6):
        await asyncio.wait([closing])
        assert closing.cancelled() is cancelled
        await reader.wait()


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
