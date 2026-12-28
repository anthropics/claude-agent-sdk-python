"""Tests for ClaudeAgentOptions.mcp_servers_delivery.

Covers which servers go on the command line and which go in the initialize
request, and how the answer to that request is handled.
"""

import json
from enum import Enum
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import anyio
import pytest

from claude_agent_sdk import (
    ClaudeAgentOptions,
    ClaudeSDKClient,
    CLIConnectionError,
    ProcessError,
    ResultError,
    create_sdk_mcp_server,
    query,
)
from claude_agent_sdk._internal.query import Query
from claude_agent_sdk._internal.transport.subprocess_cli import (
    SubprocessCLITransport,
    mcp_servers_for_initialize,
)

TOKEN = "made-up-token"
STDIO = {"type": "stdio", "command": "server", "env": {"API_TOKEN": TOKEN}}
HTTP = {"type": "http", "url": "https://x.test", "headers": {"Authorization": TOKEN}}


def _options(**kwargs: Any) -> ClaudeAgentOptions:
    return ClaudeAgentOptions(cli_path="/usr/bin/claude", **kwargs)


def _command(**kwargs: Any) -> list[str]:
    transport = SubprocessCLITransport(prompt="hi", options=_options(**kwargs))
    return transport._build_command()


def _mcp_config(cmd: list[str]) -> Any:
    return cmd[cmd.index("--mcp-config") + 1]


def _sdk_server() -> Any:
    return create_sdk_mcp_server(name="calc", tools=[])


class TestCommandLine:
    @pytest.mark.parametrize("delivery", [None, "argv"])
    def test_default_and_argv_use_the_flag(self, delivery: Any) -> None:
        cmd = _command(
            mcp_servers={"files": STDIO, "api": HTTP}, mcp_servers_delivery=delivery
        )
        assert json.loads(_mcp_config(cmd)) == {
            "mcpServers": {"files": STDIO, "api": HTTP}
        }
        assert "--await-initialize" not in cmd

    def test_initialize_keeps_servers_off_the_command_line(self) -> None:
        cmd = _command(
            mcp_servers={"files": STDIO, "api": HTTP},
            mcp_servers_delivery="initialize",
        )
        assert cmd.count("--await-initialize") == 1
        assert "--mcp-config" not in cmd
        assert TOKEN not in " ".join(cmd)

    def test_in_process_servers_stay_on_the_flag_beside_the_others(self) -> None:
        cmd = _command(
            mcp_servers={"files": STDIO, "calc": _sdk_server()},
            mcp_servers_delivery="initialize",
        )
        assert cmd.count("--await-initialize") == 1
        assert json.loads(_mcp_config(cmd)) == {
            "mcpServers": {"calc": {"type": "sdk", "name": "calc"}}
        }
        assert TOKEN not in " ".join(cmd)

    def test_in_process_servers_alone_add_no_await_flag(self) -> None:
        cmd = _command(
            mcp_servers={"calc": _sdk_server()}, mcp_servers_delivery="initialize"
        )
        assert "--await-initialize" not in cmd
        assert "calc" in _mcp_config(cmd)

    def test_empty_servers_add_nothing(self) -> None:
        cmd = _command(mcp_servers={}, mcp_servers_delivery="initialize")
        assert "--await-initialize" not in cmd
        assert "--mcp-config" not in cmd

    @pytest.mark.parametrize(
        "path", ["/path/to/mcp.json", Path("/path/to/mcp.json"), "relative.json"]
    )
    def test_file_path_stays_on_the_flag(self, path: Any) -> None:
        cmd = _command(mcp_servers=path, mcp_servers_delivery="initialize")
        assert _mcp_config(cmd) == str(path)
        assert "--await-initialize" not in cmd

    def test_inline_json_string_is_sent_like_a_dict(self) -> None:
        cmd = _command(
            mcp_servers=json.dumps({"mcpServers": {"files": STDIO}}),
            mcp_servers_delivery="initialize",
        )
        assert cmd.count("--await-initialize") == 1
        assert "--mcp-config" not in cmd
        assert TOKEN not in " ".join(cmd)

    @pytest.mark.parametrize("prefix", ["\ufeff", " \n"])
    def test_json_string_claude_code_would_trim_is_sent_too(self, prefix: str) -> None:
        cmd = _command(
            mcp_servers=prefix + json.dumps({"mcpServers": {"files": STDIO}}),
            mcp_servers_delivery="initialize",
        )
        assert cmd.count("--await-initialize") == 1
        assert TOKEN not in " ".join(cmd)

    def test_json_string_in_an_enum_is_sent_too(self) -> None:
        class Config(str, Enum):
            PROD = json.dumps({"mcpServers": {"files": STDIO}})

        cmd = _command(mcp_servers=Config.PROD, mcp_servers_delivery="initialize")
        assert cmd.count("--await-initialize") == 1
        assert TOKEN not in " ".join(cmd)

    def test_path_object_may_contain_a_brace(self) -> None:
        path = Path("/tmp/{run}/mcp.json")
        cmd = _command(mcp_servers=path, mcp_servers_delivery="initialize")
        assert _mcp_config(cmd) == str(path)

    def test_path_string_with_a_brace_is_told_to_use_path(self) -> None:
        with pytest.raises(ValueError, match=r"must be a pathlib\.Path"):
            _command(
                mcp_servers="/tmp/{run}/mcp.json", mcp_servers_delivery="initialize"
            )

    def test_very_deep_json_string_is_refused_under_initialize(self) -> None:
        with pytest.raises(ValueError, match="mcp_servers"):
            _command(mcp_servers='{"a":' * 200_000, mcp_servers_delivery="initialize")

    def test_in_process_entry_in_a_json_string_stays_on_the_flag(self) -> None:
        sdk_entry = {"type": "sdk", "name": "calc"}
        cmd = _command(
            mcp_servers=json.dumps({"mcpServers": {"files": STDIO, "calc": sdk_entry}}),
            mcp_servers_delivery="initialize",
        )
        assert json.loads(_mcp_config(cmd)) == {"mcpServers": {"calc": sdk_entry}}
        assert TOKEN not in " ".join(cmd)

    def test_inline_json_string_stays_as_written_by_default(self) -> None:
        config = json.dumps({"mcpServers": {"files": STDIO}})
        assert _mcp_config(_command(mcp_servers=config)) == config

    @pytest.mark.parametrize(
        "text",
        [
            f'{{"mcpServers": {{"files": "{TOKEN}"',
            f'  {{"servers": "{TOKEN}"}}',
            f'{{"mcpServers": "{TOKEN}"}}',
            f'[{{"mcpServers": {{"files": "{TOKEN}"}}}}]',
            f'// comment\n{{"mcpServers": {{"files": "{TOKEN}"}}}}',
        ],
    )
    def test_unreadable_json_string_is_refused_without_echoing_it(
        self, text: str
    ) -> None:
        with pytest.raises(ValueError, match="mcp_servers") as caught:
            _command(mcp_servers=text, mcp_servers_delivery="initialize")
        assert TOKEN not in str(caught.value)

    @pytest.mark.parametrize(
        "extra_args",
        [{"sdk-url": "wss://x.test"}, {"sdk-url=wss://x.test": None}],
    )
    def test_sdk_url_launch_keeps_the_flag(self, extra_args: dict[str, Any]) -> None:
        cmd = _command(
            mcp_servers={"files": STDIO},
            mcp_servers_delivery="initialize",
            extra_args=extra_args,
        )
        assert "files" in _mcp_config(cmd)
        assert "--await-initialize" not in cmd

    def test_bundled_resume_passes_the_await_flag_once(self) -> None:
        transport = SubprocessCLITransport(
            prompt="hi",
            options=ClaudeAgentOptions(
                resume="0a1b2c3d-0000-4000-8000-000000000000",
                mcp_servers={"files": STDIO},
                mcp_servers_delivery="initialize",
            ),
        )
        transport._cli_path = "/sdk/_bundled/claude"
        with patch.object(
            transport, "_find_bundled_cli", return_value="/sdk/_bundled/claude"
        ):
            assert transport._build_command().count("--await-initialize") == 1

    def test_unknown_delivery_is_refused(self) -> None:
        with pytest.raises(ValueError, match="Invalid mcp_servers_delivery"):
            _command(mcp_servers={"files": STDIO}, mcp_servers_delivery="stdin")


class TestServersForInitialize:
    def test_names_only_what_left_the_command_line(self) -> None:
        options = _options(
            mcp_servers={"files": STDIO, "calc": _sdk_server()},
            mcp_servers_delivery="initialize",
        )
        assert mcp_servers_for_initialize(options) == {"files": STDIO}

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"mcp_servers": {"files": STDIO}},
            {"mcp_servers": {"files": STDIO}, "mcp_servers_delivery": "argv"},
            {"mcp_servers": {}, "mcp_servers_delivery": "initialize"},
            {"mcp_servers": "/path.json", "mcp_servers_delivery": "initialize"},
        ],
    )
    def test_none_when_nothing_goes_that_way(self, kwargs: dict[str, Any]) -> None:
        assert mcp_servers_for_initialize(_options(**kwargs)) is None


def _initialize(reply: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """Run Query.initialize() against a stubbed answer; return the request."""
    captured: dict[str, Any] = {}

    async def run() -> None:
        transport = AsyncMock()
        transport.is_ready = Mock(return_value=True)
        q = Query(transport=transport, is_streaming_mode=True, **kwargs)

        async def fake_send(request: dict[str, Any], timeout: float) -> dict[str, Any]:
            captured.update(request)
            return reply

        with patch.object(q, "_send_control_request", side_effect=fake_send):
            await q.initialize()

    anyio.run(run)
    return captured


class TestInitializeAnswer:
    SERVERS = {"files": STDIO}

    def test_request_carries_the_servers(self) -> None:
        sent = _initialize({"mcp_servers_applied": True}, mcp_servers=self.SERVERS)
        assert sent["mcpServers"] == self.SERVERS

    @pytest.mark.parametrize(
        "reply",
        [
            {},
            {"mcp_servers_applied": False},
            {"mcp_servers_applied": None},
        ],
    )
    def test_other_answers_end_the_session(self, reply: dict[str, Any]) -> None:
        with pytest.raises(CLIConnectionError, match="did not load the MCP servers"):
            _initialize(reply, mcp_servers=self.SERVERS)

    def test_refusal_names_the_version_when_reported(self) -> None:
        with pytest.raises(CLIConnectionError, match=r"Claude Code 2\.1\.325 did not"):
            _initialize({"claude_code_version": "2.1.325"}, mcp_servers=self.SERVERS)

    def test_no_servers_sends_no_field_and_needs_no_answer(self) -> None:
        assert "mcpServers" not in _initialize({})


def _fake_session(reply: dict[str, Any]) -> tuple[AsyncMock, list[dict[str, Any]]]:
    """Make a transport that answers initialize and records what was written."""
    written: list[dict[str, Any]] = []
    incoming = anyio.create_memory_object_stream[dict[str, Any]](max_buffer_size=10)
    transport = AsyncMock()
    transport.is_ready = Mock(return_value=True)

    async def write(data: str) -> None:
        message = json.loads(data)
        written.append(message)
        if message.get("type") == "control_request":
            await incoming[0].send(
                {
                    "type": "control_response",
                    "response": {
                        "subtype": "success",
                        "request_id": message["request_id"],
                        "response": reply,
                    },
                }
            )
        elif message.get("type") == "user":
            await incoming[0].send(
                {
                    "type": "result",
                    "subtype": "success",
                    "duration_ms": 1,
                    "duration_api_ms": 1,
                    "is_error": False,
                    "num_turns": 1,
                    "session_id": "s",
                }
            )

    async def read_messages() -> Any:
        with incoming[1]:
            async for message in incoming[1]:
                yield message

    async def finish() -> None:
        incoming[0].close()

    transport.write = AsyncMock(side_effect=write)
    transport.read_messages = read_messages
    transport.end_input = AsyncMock(side_effect=finish)
    transport.close = AsyncMock(side_effect=finish)
    return transport, written


@pytest.mark.anyio
class TestEntryPoints:
    """Both entry points send what the transport left off the command line."""

    OPTIONS = {"mcp_servers": {"files": STDIO}, "mcp_servers_delivery": "initialize"}

    async def test_query_sends_the_servers_then_the_prompt(self) -> None:
        transport, written = _fake_session({"mcp_servers_applied": True})
        options = _options(**self.OPTIONS)
        async for _ in query(prompt="hi", options=options, transport=transport):
            pass
        assert written[0]["request"]["mcpServers"] == {"files": STDIO}
        assert [m["type"] for m in written][:2] == ["control_request", "user"]

    async def test_query_sends_no_prompt_when_the_answer_is_missing(self) -> None:
        transport, written = _fake_session({})
        options = _options(**self.OPTIONS)
        with pytest.raises(CLIConnectionError, match="did not load"):
            async for _ in query(prompt="hi", options=options, transport=transport):
                pass
        assert not [m for m in written if m["type"] == "user"]
        transport.close.assert_awaited()

    async def test_client_sends_the_servers_and_reports_the_answer(self) -> None:
        transport, written = _fake_session({"mcp_servers_applied": True})
        options = _options(**self.OPTIONS)
        async with ClaudeSDKClient(options=options, transport=transport) as client:
            info = await client.get_server_info()
        assert info is not None
        assert info["mcp_servers_applied"] is True
        assert written[0]["request"]["mcpServers"] == {"files": STDIO}

    async def test_client_ends_the_session_when_the_answer_is_missing(self) -> None:
        transport, written = _fake_session({})
        client = ClaudeSDKClient(options=_options(**self.OPTIONS), transport=transport)
        with pytest.raises(CLIConnectionError, match="did not load"):
            await client.connect("hi")
        assert not [m for m in written if m["type"] == "user"]
        transport.close.assert_awaited()

    async def test_query_refuses_a_bad_setting_before_connecting(self) -> None:
        transport = AsyncMock()
        options = _options(mcp_servers='{"broken', mcp_servers_delivery="initialize")
        with pytest.raises(ValueError, match="mcp_servers"):
            async for _ in query(prompt="hi", options=options, transport=transport):
                pass
        transport.connect.assert_not_awaited()

    async def test_client_refuses_a_bad_setting_before_connecting(self) -> None:
        transport = AsyncMock()
        options = _options(mcp_servers='{"broken', mcp_servers_delivery="initialize")
        with pytest.raises(ValueError, match="mcp_servers"):
            await ClaudeSDKClient(options=options, transport=transport).connect("hi")
        transport.connect.assert_not_awaited()


_RESULT = {"type": "result", "subtype": "success", "is_error": False}
_FIRST: dict[str, Any] = {"type": "user", "message": {"role": "user", "content": "1"}}
_SECOND: dict[str, Any] = {"type": "user", "message": {"role": "user", "content": "2"}}


def _state(state: str) -> dict[str, Any]:
    return {"type": "system", "subtype": "session_state_changed", "state": state}


async def _stream(
    frames: Any, prompts: Any = (_FIRST,), servers: Any = None
) -> tuple[list[dict[str, Any]], list[bool], Exception | None]:
    """Stream ``prompts``, then read ``frames(first uuid)``, a list of batches. Return
    what was written, whether stdin was closed after each batch, and the reader's error.
    """
    send, receive = anyio.create_memory_object_stream[Any](max_buffer_size=20)
    written: list[dict[str, Any]] = []
    transport = AsyncMock()
    transport.write = AsyncMock(side_effect=lambda x: written.append(json.loads(x)))

    async def read_messages() -> Any:
        with receive:
            async for frame in receive:
                if isinstance(frame, Exception):
                    raise frame
                yield frame

    async def stream() -> Any:
        for prompt in prompts:
            yield prompt

    transport.read_messages = read_messages
    q = Query(
        transport=transport,
        is_streaming_mode=True,
        can_use_tool=AsyncMock(),
        mcp_servers={"files": STDIO} if servers is None else servers,
    )
    q._initialization_result = {"session_state": "running"}
    await q.start()
    q.spawn_task(q.stream_input(stream()))
    closed: list[bool] = []
    error = None
    with anyio.fail_after(5):
        for _ in range(20):
            await anyio.sleep(0)
        for batch in frames(written[0].get("uuid") if written else None):
            for frame in batch:
                await send.send(frame)
            for _ in range(20):
                await anyio.sleep(0)
            closed.append(transport.end_input.await_count > 0)
        send.close()
        try:
            async for _ in q.receive_messages():
                pass
        except Exception as e:
            error = e
    await q.close()
    return written, closed, error


def _prompt(uuid: str, state: str) -> dict[str, Any]:
    return {"type": "command_lifecycle", "command_uuid": uuid, "state": state}


@pytest.mark.anyio
class TestPromptBehindATurnOfTheCli:
    """The CLI can start a turn by itself right after it answers initialize. The
    end of that turn, read after the first prompt is written, isn't the prompt's."""

    @pytest.mark.parametrize("queued", [False, True])
    @pytest.mark.parametrize(
        ("other", "own"),
        [
            ([_RESULT, _state("idle")], [_RESULT, _state("idle")]),
            ([_state("idle"), _RESULT], [_state("idle"), _RESULT]),
            ([_RESULT], [_RESULT]),
        ],
        ids=["result, idle", "idle, result", "no session state"],
    )
    async def test_stdin_stays_open_until_the_prompt_is_done(
        self, other: Any, own: Any, queued: bool
    ) -> None:
        _, closed, _ = await _stream(
            lambda uuid: [
                [_prompt("the other turn's", "completed"), *other],
                [_prompt(uuid, "queued"), *(other if queued else [])],
                [_prompt(uuid, "started")],
                own,
            ]
        )
        assert closed == [False, False, False, True]

    async def test_prompt_dropped_by_the_cli_ends_the_run(self) -> None:
        _, closed, _ = await _stream(
            lambda uuid: [[_prompt(uuid, "completed"), _RESULT, _state("idle")]]
        )
        assert closed == [True]

    async def test_prompt_that_cannot_be_written_does_not_hold_the_run(self) -> None:
        written, closed, _ = await _stream(
            lambda uuid: [[_RESULT, _state("idle")]], ({**_FIRST, "bad": {1}},)
        )
        assert (written, closed) == ([], [True])

    async def test_error_result_keeps_its_type(self) -> None:
        failed = {**_RESULT, "is_error": True, "result": "boom"}
        _, _, error = await _stream(
            lambda uuid: [
                [
                    _prompt(uuid, "started"),
                    failed,
                    _prompt(uuid, "cancelled"),
                    _state("idle"),
                    ProcessError("exit", exit_code=1),
                ]
            ]
        )
        assert isinstance(error, ResultError)

    async def test_only_the_first_prompt_gets_a_uuid(self) -> None:
        written, _, _ = await _stream(lambda uuid: [], (_FIRST, _SECOND))
        assert written == [{**_FIRST, "uuid": written[0]["uuid"]}, _SECOND]
        assert "uuid" not in _FIRST

    async def test_item_before_the_first_prompt_does_not_count(self) -> None:
        setup = {"type": "update_environment_variables", "variables": {"X": "1"}}
        written, closed, _ = await _stream(
            lambda _: [[_RESULT, _state("idle")]], (setup, _FIRST, _SECOND)
        )
        assert written == [setup, {**_FIRST, "uuid": written[1].get("uuid")}, _SECOND]
        assert written[1]["uuid"]
        assert closed == [False]

    async def test_the_apps_own_uuid_stays(self) -> None:
        written, _, _ = await _stream(lambda uuid: [], ({**_FIRST, "uuid": "mine"},))
        assert written == [{**_FIRST, "uuid": "mine"}]

    async def test_prompts_are_unchanged_without_the_servers(self) -> None:
        written, closed, _ = await _stream(
            lambda uuid: [[_RESULT, _state("idle")]], servers={}
        )
        assert (written, closed) == ([_FIRST], [True])


class _OwnTransport(SubprocessCLITransport):
    """A real SubprocessCLITransport that talks to a fake session."""

    def __init__(self, options: ClaudeAgentOptions, fake: AsyncMock) -> None:
        super().__init__(prompt="hi", options=options)
        self.fake = fake

    async def connect(self) -> None:
        pass

    async def write(self, data: str) -> None:
        await self.fake.write(data)

    def read_messages(self) -> Any:
        return self.fake.read_messages()

    async def end_input(self) -> None:
        await self.fake.end_input()

    async def close(self) -> None:
        await self.fake.close()

    def is_ready(self) -> bool:
        return True


@pytest.mark.anyio
class TestCallersOwnSubprocessTransportEntryPoints:
    """Both entry points send what that transport left off its command line."""

    OPTIONS = {"mcp_servers": {"files": STDIO}, "mcp_servers_delivery": "initialize"}

    async def test_query(self) -> None:
        fake, written = _fake_session({"mcp_servers_applied": True})
        own = _OwnTransport(_options(**self.OPTIONS), fake)
        async for _ in query(prompt="hi", options=_options(), transport=own):
            pass
        assert written[0]["request"]["mcpServers"] == {"files": STDIO}

    async def test_client(self) -> None:
        fake, written = _fake_session({"mcp_servers_applied": True})
        own = _OwnTransport(_options(**self.OPTIONS), fake)
        async with ClaudeSDKClient(options=_options(), transport=own):
            pass
        assert written[0]["request"]["mcpServers"] == {"files": STDIO}

    async def test_servers_set_while_connecting_are_sent(self) -> None:
        class Late(_OwnTransport):
            async def connect(self) -> None:
                self._options = _options(**TestEntryPoints.OPTIONS)

        fake, written = _fake_session({"mcp_servers_applied": True})
        async for _ in query(
            prompt="hi", options=_options(), transport=Late(_options(), fake)
        ):
            pass
        assert written[0]["request"]["mcpServers"] == {"files": STDIO}

        fake, written = _fake_session({"mcp_servers_applied": True})
        async with ClaudeSDKClient(
            options=_options(), transport=Late(_options(), fake)
        ):
            pass
        assert written[0]["request"]["mcpServers"] == {"files": STDIO}

    async def test_setting_refused_after_connecting_closes_the_transport(self) -> None:
        class Broken(_OwnTransport):
            async def connect(self) -> None:
                self._options = _options(
                    mcp_servers='{"broken', mcp_servers_delivery="initialize"
                )

        fake, written = _fake_session({})
        with pytest.raises(ValueError, match="mcp_servers"):
            async for _ in query(
                prompt="hi", options=_options(), transport=Broken(_options(), fake)
            ):
                pass
        fake.close.assert_awaited()
        assert not written

        fake, written = _fake_session({})
        client = ClaudeSDKClient(options=_options(), transport=Broken(_options(), fake))
        with pytest.raises(ValueError, match="mcp_servers"):
            await client.connect("hi")
        fake.close.assert_awaited()
        assert not written


class TestCallersOwnSubprocessTransport:
    """Its own options built the command line, so they decide what is sent."""

    def test_its_options_win_over_the_sessions(self) -> None:
        own = SubprocessCLITransport(
            prompt="hi",
            options=_options(
                mcp_servers={"files": STDIO}, mcp_servers_delivery="initialize"
            ),
        )
        assert mcp_servers_for_initialize(_options(), own) == {"files": STDIO}

    def test_its_argv_delivery_wins_over_the_sessions(self) -> None:
        own = SubprocessCLITransport(
            prompt="hi",
            options=_options(mcp_servers={"files": STDIO}, mcp_servers_delivery="argv"),
        )
        session = _options(
            mcp_servers={"files": STDIO}, mcp_servers_delivery="initialize"
        )
        assert mcp_servers_for_initialize(session, own) is None

    def test_subclass_that_skips_init_still_works(self) -> None:
        class Own(SubprocessCLITransport):
            def __init__(self) -> None:
                pass

        assert mcp_servers_for_initialize(_options(), Own()) is None

    def test_subclass_with_other_options_still_works(self) -> None:
        class Own(SubprocessCLITransport):
            def __init__(self) -> None:
                self._options = {"region": "x"}  # type: ignore[assignment]

        assert mcp_servers_for_initialize(_options(), Own()) is None


def test_a_config_that_isnt_json_raises_before_anything_starts() -> None:
    options = _options(
        mcp_servers={"files": {"command": Path("/bin/x")}},
        mcp_servers_delivery="initialize",
    )
    with pytest.raises(TypeError):
        mcp_servers_for_initialize(options)
