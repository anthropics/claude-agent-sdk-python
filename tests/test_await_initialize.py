"""Tests for passing --await-initialize to the CLI."""

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock, patch

import anyio
import pytest

from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, query
from claude_agent_sdk._internal.transport import Transport, subprocess_cli
from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport

FLAG = "--await-initialize"
BUNDLED_CLI_PATH = "/sdk/_bundled/claude"
CLI_PATH = "/usr/bin/claude"
SESSION = "0a1b2c3d-0000-4000-8000-000000000000"


def _launch_command(options: ClaudeAgentOptions) -> list[str]:
    """Run connect() with a mocked process and return the one command it spawned."""
    process = MagicMock()
    process.returncode = None
    commands: list[list[str]] = []

    async def open_process(cmd: list[str], **_: Any) -> MagicMock:
        commands.append(cmd)
        return process

    async def connect() -> None:
        await SubprocessCLITransport(prompt="test", options=options).connect()

    with patch("anyio.open_process", side_effect=open_process):
        anyio.run(connect)

    subprocess_cli._ACTIVE_CHILDREN.discard(process)
    assert len(commands) == 1
    return commands[0]


@contextmanager
def _bundled_cli() -> Iterator[None]:
    """Make the SDK find a bundled CLI."""
    with patch.object(
        SubprocessCLITransport, "_find_bundled_cli", return_value=BUNDLED_CLI_PATH
    ):
        yield


class TestBundledCli:
    @pytest.mark.parametrize(
        "session",
        [
            {"resume": SESSION},
            {"resume": SESSION, "fork_session": True},
            {"continue_conversation": True},
            {"extra_args": {"resume": SESSION}},
            {"extra_args": {f"resume={SESSION}": None}},
            {"extra_args": {"continue": None}},
            {"extra_args": {"from-pr": "123"}},
        ],
        ids=[
            "resume",
            "fork",
            "continue",
            "extra-args-resume",
            "extra-args-resume-in-key",
            "extra-args-continue",
            "extra-args-from-pr",
        ],
    )
    def test_resumed_session_gets_flag(self, session: dict[str, Any]) -> None:
        with _bundled_cli():
            cmd = _launch_command(ClaudeAgentOptions(**session))
        assert cmd[0] == BUNDLED_CLI_PATH
        assert FLAG in cmd

    @pytest.mark.parametrize(
        "session", [{}, {"session_id": SESSION}], ids=["default", "session-id"]
    )
    def test_new_session_gets_no_flag(self, session: dict[str, Any]) -> None:
        with _bundled_cli():
            cmd = _launch_command(ClaudeAgentOptions(**session))
        assert FLAG not in cmd

    def test_cli_path_naming_the_bundled_cli_gets_flag(self) -> None:
        with _bundled_cli():
            cmd = _launch_command(
                ClaudeAgentOptions(cli_path=BUNDLED_CLI_PATH, resume=SESSION)
            )
        assert FLAG in cmd

    @pytest.mark.parametrize(
        "extra_args",
        [
            {"sdk-url": "wss://example.test/session"},
            {"sdk-url": None},
            {"sdk-url=wss://example.test/session": None},
        ],
        ids=["value", "no-value", "value-in-key"],
    )
    def test_sdk_url_leaves_flag_off(self, extra_args: dict[str, str | None]) -> None:
        with _bundled_cli():
            cmd = _launch_command(
                ClaudeAgentOptions(resume=SESSION, extra_args=extra_args)
            )
        assert FLAG not in cmd

    def test_similar_extra_arg_keeps_flag_on(self) -> None:
        with _bundled_cli():
            cmd = _launch_command(
                ClaudeAgentOptions(resume=SESSION, extra_args={"sdk-url-suffix": None})
            )
        assert FLAG in cmd


class TestOtherClis:
    def test_cli_path_gets_no_flag(self) -> None:
        with _bundled_cli():
            cmd = _launch_command(ClaudeAgentOptions(cli_path=CLI_PATH, resume=SESSION))
        assert cmd[0] == CLI_PATH
        assert FLAG not in cmd

    def test_cli_found_on_path_gets_no_flag(self) -> None:
        with (
            patch.object(
                SubprocessCLITransport, "_find_bundled_cli", return_value=None
            ),
            patch(
                "claude_agent_sdk._internal.transport.subprocess_cli.platform.system",
                return_value="Linux",
            ),
            patch(
                "claude_agent_sdk._internal.transport.subprocess_cli.shutil.which",
                return_value="/bin/claude",
            ),
        ):
            cmd = _launch_command(ClaudeAgentOptions(resume=SESSION))
        assert cmd[0] == "/bin/claude"
        assert FLAG not in cmd

    def test_extra_args_can_set_the_flag(self) -> None:
        cmd = _launch_command(
            ClaudeAgentOptions(
                cli_path=CLI_PATH, resume=SESSION, extra_args={"await-initialize": None}
            )
        )
        assert cmd.count(FLAG) == 1


class _RecordingTransport(Transport):
    """Records each stdin line and answers just enough for the SDK to finish."""

    def __init__(self) -> None:
        self.lines: list[dict[str, Any]] = []
        self._send, self._receive = anyio.create_memory_object_stream[dict[str, Any]](
            max_buffer_size=16
        )

    async def connect(self) -> None:
        pass

    async def write(self, data: str) -> None:
        line = json.loads(data)
        self.lines.append(line)
        if line["type"] == "control_request":
            await self._send.send(
                {
                    "type": "control_response",
                    "response": {
                        "subtype": "success",
                        "request_id": line["request_id"],
                        "response": {},
                    },
                }
            )
        elif line["type"] == "user":
            await self._send.send(
                {
                    "type": "result",
                    "subtype": "success",
                    "duration_ms": 1,
                    "duration_api_ms": 1,
                    "is_error": False,
                    "num_turns": 1,
                    "session_id": "session",
                }
            )

    def read_messages(self) -> AsyncIterator[dict[str, Any]]:
        return self._read()

    async def _read(self) -> AsyncIterator[dict[str, Any]]:
        async for message in self._receive:
            yield message

    async def close(self) -> None:
        self._send.close()

    def is_ready(self) -> bool:
        return True

    async def end_input(self) -> None:
        self._send.close()


async def _prompt_stream() -> AsyncIterator[dict[str, Any]]:
    yield {
        "type": "user",
        "session_id": "",
        "message": {"role": "user", "content": "hello"},
        "parent_tool_use_id": None,
    }


async def _run_query(transport: Transport, prompt: Any) -> None:
    async for _ in query(prompt=prompt, transport=transport):
        pass


async def _run_client(transport: Transport, prompt: Any) -> None:
    client = ClaudeSDKClient(transport=transport)
    await client.connect(prompt)
    await client.disconnect()


@pytest.mark.parametrize("backend", ["asyncio", "trio"])
@pytest.mark.parametrize(
    ("run", "make_prompt"),
    [
        (_run_query, lambda: "hello"),
        (_run_query, _prompt_stream),
        (_run_client, lambda: None),
        (_run_client, lambda: "hello"),
        (_run_client, _prompt_stream),
    ],
    ids=[
        "query-string",
        "query-stream",
        "client-no-prompt",
        "client-string",
        "client-stream",
    ],
)
def test_initialize_is_the_first_stdin_line(
    run: Any, make_prompt: Any, backend: str
) -> None:
    # Under --await-initialize the CLI exits on any other first line.
    transport = _RecordingTransport()

    async def _test() -> None:
        with anyio.fail_after(5):
            await run(transport, make_prompt())

    anyio.run(_test, backend=backend)

    assert transport.lines[0]["type"] == "control_request"
    assert transport.lines[0]["request"]["subtype"] == "initialize"
