"""A prompt stream can't include Claude Code's control messages.

Each way a stream reaches Claude Code is checked: ``query()`` and
``ClaudeSDKClient.connect()`` (both through ``Query.stream_input``), and
``ClaudeSDKClient.query()``.
"""

import json
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import anyio
import pytest

from claude_agent_sdk import (
    ClaudeAgentOptions,
    ClaudeSDKClient,
    HookMatcher,
    ResultMessage,
    query,
)
from claude_agent_sdk._internal.query import Query, refuse_control_message

CONTROL_TYPES = [
    "bash_command",
    "control_cancel_request",
    "control_request",
    "control_response",
    "queued_notification",
    "session_notice",
    "workflow_launch",
]

_RESULT = {
    "type": "result",
    "subtype": "success",
    "duration_ms": 1,
    "duration_api_ms": 1,
    "is_error": False,
    "num_turns": 1,
    "session_id": "test",
    "total_cost_usd": 0.0,
}


def _user(text: str) -> dict[str, Any]:
    return {"type": "user", "message": {"role": "user", "content": text}}


def _control(kind: str) -> dict[str, Any]:
    return {"type": kind, "request_id": "r1", "request": {"subtype": "interrupt"}}


async def _stream(*messages: dict[str, Any]):
    for message in messages:
        yield message


class _Cli:
    """A stand-in for Claude Code that answers each prompt with a result.

    It first asks the SDK to run the UserPromptSubmit hook and waits for the
    answer, as Claude Code does. ``events`` records what happened, in order.
    """

    def __init__(self) -> None:
        self.events: list[str] = []
        self._send, self._receive = anyio.create_memory_object_stream[dict[str, Any]](
            100
        )
        self.transport = AsyncMock()
        self.transport.read_messages = self._read
        self.transport.write = AsyncMock(side_effect=self._write)
        self.transport.end_input = AsyncMock(side_effect=self._end_input)
        self.transport.close = AsyncMock(side_effect=self._close)
        self.transport.is_ready = Mock(return_value=True)

    def options(self, **kwargs: Any) -> ClaudeAgentOptions:
        async def on_prompt(input_data: Any, tool_use_id: Any, context: Any) -> Any:
            self.events.append("hook ran")
            return {}

        return ClaudeAgentOptions(
            hooks={"UserPromptSubmit": [HookMatcher(hooks=[on_prompt])]}, **kwargs
        )

    def types_written(self) -> list[Any]:
        """The types written to stdin, without the hook answers."""
        types = [
            json.loads(call.args[0]).get("type")
            for call in self.transport.write.call_args_list
        ]
        return [t for t in types if t != "control_response"]

    async def _read(self):
        async for message in self._receive:
            yield message

    async def _write(self, data: str) -> None:
        frame = json.loads(data)
        if frame.get("type") == "user":
            self.events.append(f"prompt {frame['message']['content']}")
            self._send.send_nowait(
                {
                    "type": "control_request",
                    "request_id": "hook-1",
                    "request": {
                        "subtype": "hook_callback",
                        "callback_id": "hook_0",
                        "input": {"hook_event_name": "UserPromptSubmit"},
                        "tool_use_id": None,
                    },
                }
            )
        elif frame.get("type") == "control_response":
            self.events.append("hook answered")
            self._send.send_nowait(_RESULT)

    async def _end_input(self) -> None:
        self.events.append("stdin closed")
        self._send.close()

    async def _close(self) -> None:
        self._send.close()

    async def __aenter__(self) -> "_Cli":
        self._patch = patch.object(
            Query, "_send_control_request", AsyncMock(return_value={})
        )
        self._patch.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        self._patch.stop()
        self._send.close()
        self._receive.close()


class TestRefuseControlMessage:
    @pytest.mark.parametrize("kind", CONTROL_TYPES)
    def test_control_message_is_refused(self, kind):
        with pytest.raises(ValueError, match=f"control messages like '{kind}'"):
            refuse_control_message(json.dumps(_control(kind)) + "\n")

    @pytest.mark.parametrize(
        "message",
        [
            _user("hello"),
            _user('{"type": "control_request"}'),
            {"type": "assistant", "message": {"role": "assistant", "content": "hi"}},
            {"type": "system", "subtype": "note"},
            {"type": "update_environment_variables", "variables": {}},
            {"type": "keep_alive"},
            {"type": ["control_request"]},
            {"type": "user", "meta": {"type": "control_request"}},
            {"no_type": True},
            ["control_request"],
            "control_request",
        ],
    )
    def test_other_lines_pass(self, message):
        refuse_control_message(json.dumps(message) + "\n")


@pytest.mark.anyio
class TestQueryFunction:
    @pytest.mark.parametrize("kind", CONTROL_TYPES)
    async def test_error_follows_the_earlier_prompts_result(self, kind, caplog):
        received: list[Any] = []
        async with _Cli() as cli:
            prompt = _stream(_user("one"), _control(kind), _user("two"))
            with anyio.fail_after(5), pytest.raises(ValueError, match="control"):
                async for message in query(
                    prompt=prompt, options=cli.options(), transport=cli.transport
                ):
                    received.append(message)
        assert cli.types_written() == ["user"]
        assert cli.events == ["prompt one", "hook ran", "hook answered", "stdin closed"]
        assert isinstance(received[-1], ResultMessage)
        # An app that stops at the result doesn't get the error, so it is logged.
        assert "control messages" in caplog.text

    async def test_stream_starting_with_a_control_message(self):
        async with _Cli() as cli:
            prompt = _stream(_control("control_request"), _user("one"))
            with anyio.fail_after(5), pytest.raises(ValueError, match="control"):
                async for _ in query(
                    prompt=prompt, options=cli.options(), transport=cli.transport
                ):
                    pass
        assert cli.types_written() == []

    async def test_refusal_before_the_first_prompt_does_not_hang(self):
        """Items that start no run are not waited for, though a hook is set."""
        setup = [
            {"type": "update_environment_variables", "variables": {"X": "1"}},
            {"type": "system", "subtype": "note"},
        ]
        async with _Cli() as cli:
            prompt = _stream(*setup, _control("control_request"), _user("one"))
            with anyio.fail_after(5), pytest.raises(ValueError, match="control"):
                async for _ in query(
                    prompt=prompt, options=cli.options(), transport=cli.transport
                ):
                    pass
        assert cli.types_written() == [item["type"] for item in setup]
        assert cli.events == ["stdin closed"]

    async def test_refusal_after_an_answered_prompt_does_not_hang(self):
        """Only a prompt is waited for, not a setup item sent after its result."""
        received: list[Any] = []
        answered = anyio.Event()

        async def prompts():
            yield _user("one")
            await answered.wait()
            yield {"type": "update_environment_variables", "variables": {"X": "1"}}
            yield _control("control_request")
            yield _user("two")

        async with _Cli() as cli:
            with anyio.fail_after(5), pytest.raises(ValueError, match="control"):
                async for message in query(
                    prompt=prompts(), options=cli.options(), transport=cli.transport
                ):
                    received.append(message)
                    if isinstance(message, ResultMessage):
                        answered.set()
        assert cli.types_written() == ["user", "update_environment_variables"]
        assert sum(isinstance(m, ResultMessage) for m in received) == 1

    async def test_setup_item_keeps_the_run_open_for_a_waiting_prompt(self):
        """A turn that Claude Code started by itself can end before the prompt's
        turn starts. The setup item keeps stdin open for the prompt's hook."""
        own_turn_ended = anyio.Event()

        class OwnTurnFirst(_Cli):
            async def _write(self, data: str) -> None:
                kind = json.loads(data).get("type")
                if kind == "user":
                    self._prompt = data
                    self._send.send_nowait(_RESULT)
                elif kind == "update_environment_variables":
                    await super()._write(self._prompt)
                else:
                    await super()._write(data)

        async def prompts():
            yield _user("one")
            await own_turn_ended.wait()
            yield {"type": "update_environment_variables", "variables": {"X": "1"}}

        async with OwnTurnFirst() as cli:
            with anyio.fail_after(5):
                async for _ in query(
                    prompt=prompts(), options=cli.options(), transport=cli.transport
                ):
                    own_turn_ended.set()
        assert cli.events == ["prompt one", "hook ran", "hook answered", "stdin closed"]

    async def test_other_types_are_written_unchanged(self):
        items = [
            {"type": "system", "subtype": "note"},
            {"type": "update_environment_variables", "variables": {"X": "1"}},
            {"type": "assistant", "message": {"role": "assistant", "content": "hi"}},
            _user("one"),
        ]
        async with _Cli() as cli:
            with anyio.fail_after(5):
                async for _ in query(
                    prompt=_stream(*items),
                    options=cli.options(),
                    transport=cli.transport,
                ):
                    pass
        lines = [call.args[0] for call in cli.transport.write.call_args_list]
        assert lines[:4] == [json.dumps(item) + "\n" for item in items]


@pytest.mark.anyio
class TestClaudeSDKClient:
    @pytest.mark.parametrize("wait", [False, True])
    async def test_connect_with_stream(self, wait):
        received: list[Any] = []
        async with _Cli() as cli:
            options = cli.options(wait_for_background_agents=wait)
            client = ClaudeSDKClient(options=options, transport=cli.transport)
            try:
                with anyio.fail_after(5):
                    await client.connect(
                        _stream(_user("one"), _control("bash_command"), _user("two"))
                    )
                    with pytest.raises(ValueError, match="control messages"):
                        async for message in client.receive_messages():
                            received.append(message)
            finally:
                await client.disconnect()
        assert cli.types_written() == ["user"]
        assert isinstance(received[-1], ResultMessage)

    async def test_disconnect_ends_a_reading_loop_without_the_error(self):
        async with _Cli() as cli:
            # No result arrives, so the loop is still reading at disconnect().
            cli.transport.write = AsyncMock()
            client = ClaudeSDKClient(options=cli.options(), transport=cli.transport)

            async def read() -> None:
                async for _ in client.receive_messages():
                    pass

            with anyio.fail_after(5):
                await client.connect(_stream(_user("one"), _control("bash_command")))
                async with anyio.create_task_group() as tg:
                    tg.start_soon(read)
                    await anyio.wait_all_tasks_blocked()
                    await client.disconnect()

    @pytest.mark.parametrize("kind", CONTROL_TYPES)
    async def test_query_with_stream_raises_at_once(self, kind):
        async with _Cli() as cli:
            client = ClaudeSDKClient(options=cli.options(), transport=cli.transport)
            try:
                with anyio.fail_after(5):
                    await client.connect()
                    with pytest.raises(ValueError, match="control messages"):
                        await client.query(
                            _stream(_user("one"), _control(kind), _user("two"))
                        )
                    # The prompt before it still runs, and the session goes on.
                    received = [m async for m in client.receive_response()]
                    await client.query("three")
                    received += [m async for m in client.receive_response()]
            finally:
                await client.disconnect()
        assert cli.types_written() == ["user", "user"]
        assert sum(isinstance(m, ResultMessage) for m in received) == 2

    async def test_string_prompts_are_not_checked(self):
        async with _Cli() as cli:
            client = ClaudeSDKClient(options=cli.options(), transport=cli.transport)
            try:
                with anyio.fail_after(5):
                    await client.connect('{"type": "bash_command"}')
                    await client.query('{"type": "bash_command"}')
            finally:
                await client.disconnect()
        assert cli.types_written() == ["user", "user"]
