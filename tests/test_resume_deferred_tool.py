"""Tests for keeping stdin open after an empty prompt stream while the CLI reruns
a tool call that a hook deferred, so that the app's hooks, can_use_tool and SDK
MCP servers can be asked about it.
"""

import json
from collections.abc import AsyncIterator
from typing import Any

import anyio
import pytest

from claude_agent_sdk import (
    ClaudeAgentOptions,
    ClaudeSDKClient,
    CLIConnectionError,
    HookContext,
    HookInput,
    HookJSONOutput,
    HookMatcher,
    PermissionResultAllow,
    ResultMessage,
    create_sdk_mcp_server,
    query,
)
from claude_agent_sdk._internal.transport import Transport

REQUEST_ID = "deferred-call"
HOOK_REQUEST = {
    "subtype": "hook_callback",
    "callback_id": "hook_0",
    "input": {"hook_event_name": "PreToolUse"},
    "tool_use_id": "toolu_deferred",
}
PERMISSION_REQUEST = {
    "subtype": "can_use_tool",
    "tool_name": "Write",
    "input": {},
    "tool_use_id": "toolu_deferred",
}
MCP_REQUEST = {
    "subtype": "mcp_message",
    "server_name": "tools",
    "message": {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
}


def _result(stop_reason: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "type": "result",
        "subtype": "success",
        "duration_ms": 1,
        "duration_api_ms": 1,
        "is_error": False,
        "num_turns": 1,
        "session_id": "session",
        "stop_reason": stop_reason,
    }
    if stop_reason == "tool_deferred":
        result["deferred_tool_use"] = {
            "id": "toolu_deferred",
            "name": "Write",
            "input": {},
        }
    return result


def _state(state: str) -> dict[str, Any]:
    return {
        "type": "system",
        "subtype": "session_state_changed",
        "state": state,
        "sdk_host_only": True,
    }


async def _settle() -> None:
    """Let the SDK's other tasks run until they next wait."""
    for _ in range(20):
        await anyio.sleep(0)


class _ResumedCli(Transport):
    """Plays Claude Code resuming a session with a tool call that a hook deferred.

    After the app's prompt stream ends, it sends ``request`` to the app and, once
    that's answered, an "end_turn" result. If stdin was closed with no prompt
    written, it can't reach the app, so it sends a "tool_deferred" result instead.
    With ``asks_app=False``, as for an app with no hooks, can_use_tool or SDK MCP
    server, it sends no request and an "end_turn" result. With ``first_state``,
    it reports that session state right after its answer to initialize, and
    "idle" after its result. With ``idle_without_result``, it instead reports
    "idle" with no request and no result, "before" or "after" the app's prompt
    stream ends, as for a run that turned out to have nothing to do. With
    ``idle_before_request``, it reports a stray "idle" just before its request.
    It ends once stdin is closed.
    """

    def __init__(
        self,
        init_reply: dict[str, Any],
        stream_done: anyio.Event,
        request: dict[str, Any] | None = None,
        asks_app: bool = True,
        first_state: str | None = None,
        idle_without_result: str | None = None,
        idle_before_request: bool = False,
    ) -> None:
        self.init_reply = init_reply
        self.asks_app = asks_app
        self.first_state = first_state
        self.idle_without_result = idle_without_result
        self.idle_before_request = idle_before_request
        self.request = request or HOOK_REQUEST
        self.stream_done = stream_done
        self.events: list[str] = []
        self.open_when_result_sent: bool | None = None
        self.result_sent = anyio.Event()
        self._input_closed = anyio.Event()
        self._hook_answered = anyio.Event()
        self._prompted = False
        self._send, self._receive = anyio.create_memory_object_stream[dict[str, Any]](
            max_buffer_size=16
        )

    async def connect(self) -> None:
        pass

    def is_ready(self) -> bool:
        return True

    async def write(self, data: str) -> None:
        for line in data.splitlines():
            frame = json.loads(line)
            if frame["type"] == "control_request":
                if frame["request"]["subtype"] == "initialize":
                    await self._send.send(
                        {
                            "type": "control_response",
                            "response": {
                                "subtype": "success",
                                "request_id": frame["request_id"],
                                "response": self.init_reply,
                            },
                        }
                    )
            elif frame["type"] == "control_response":
                response = frame["response"]
                if response["request_id"] == REQUEST_ID:
                    assert response["subtype"] == "success", response
                    self.events.append("call answered")
                    self._hook_answered.set()
            elif frame["type"] == "user":
                self._prompted = True

    async def end_input(self) -> None:
        self.events.append("input closed")
        self._input_closed.set()

    async def close(self) -> None:
        self._input_closed.set()
        self._hook_answered.set()

    def read_messages(self) -> AsyncIterator[dict[str, Any]]:
        return self._run()

    async def _run(self) -> AsyncIterator[dict[str, Any]]:
        yield await self._receive.receive()  # the answer to initialize
        if self.first_state is not None:
            yield _state(self.first_state)
        if self.idle_without_result == "before":
            yield self._send_idle()
        await self.stream_done.wait()
        await _settle()
        if self.idle_without_result is not None:
            if self.idle_without_result == "after":
                yield self._send_idle()
            await self._input_closed.wait()
            return
        if not self.asks_app:
            yield self._send_result("end_turn")
        elif self._input_closed.is_set() and not self._prompted:
            yield self._send_result("tool_deferred")
        else:
            if self.idle_before_request:
                yield self._send_idle()
                await _settle()
            yield {
                "type": "control_request",
                "request_id": REQUEST_ID,
                "request": self.request,
            }
            await self._hook_answered.wait()
            await _settle()
            yield self._send_result("end_turn")
        if self.first_state is not None:
            yield _state("idle")
        await self._input_closed.wait()

    def _send_idle(self) -> dict[str, Any]:
        self.events.append("idle")
        return _state("idle")

    def _send_result(self, stop_reason: str) -> dict[str, Any]:
        self.events.append(f"result {stop_reason}")
        self.open_when_result_sent = not self._input_closed.is_set()
        self.result_sent.set()
        return _result(stop_reason)


async def _allow(
    input_data: HookInput, tool_use_id: str | None, context: HookContext
) -> HookJSONOutput:
    return {}


def _hooks() -> dict[str, Any]:
    return {"hooks": {"PreToolUse": [HookMatcher(hooks=[_allow])]}}


def _run(
    init_reply: dict[str, Any],
    options: dict[str, Any],
    *,
    prompts: int = 0,
    end_stream_after_result: bool = False,
    bad_prompt_after_result: bool = False,
    use_client: bool = False,
    backend: str = "asyncio",
    request: dict[str, Any] | None = None,
    asks_app: bool = True,
    first_state: str | None = None,
    idle_without_result: str | None = None,
    idle_before_request: bool = False,
) -> tuple[_ResumedCli, list[Any]]:
    """Resume over a scripted CLI with a prompt stream of ``prompts`` prompts."""
    stream_done = anyio.Event()
    cli = _ResumedCli(
        init_reply,
        stream_done,
        request,
        asks_app,
        first_state,
        idle_without_result,
        idle_before_request,
    )

    async def prompt_stream() -> AsyncIterator[dict[str, Any]]:
        for _ in range(prompts):
            yield {
                "type": "user",
                "message": {"role": "user", "content": "go on"},
                "parent_tool_use_id": None,
                "session_id": "",
            }
        # Let the SDK read what the CLI has sent so far.
        await _settle()
        if end_stream_after_result or bad_prompt_after_result:
            stream_done.set()
            await cli.result_sent.wait()
            await _settle()
        if bad_prompt_after_result:
            yield {"type": "user", "message": object()}
        stream_done.set()

    async def _test() -> list[Any]:
        opts = ClaudeAgentOptions(resume="session", **options)
        with anyio.fail_after(5):
            if not use_client:
                return [
                    m
                    async for m in query(
                        prompt=prompt_stream(), options=opts, transport=cli
                    )
                ]
            client = ClaudeSDKClient(options=opts, transport=cli)
            await client.connect(prompt_stream())
            try:
                return [m async for m in client.receive_response()]
            finally:
                await client.disconnect()

    return cli, anyio.run(_test, backend=backend)


def _stop_reasons(messages: list[Any]) -> list[Any]:
    return [m.stop_reason for m in messages if isinstance(m, ResultMessage)]


DEFERRED: dict[str, Any] = {"commands": [], "resumes_deferred_tool": True}
NOT_DEFERRED: dict[str, Any] = {"commands": []}
RUNNING_AT_CONNECT: dict[str, Any] = {"commands": [], "session_state": "running"}

# Ways the CLI can show that it is running, or will run, the deferred call:
# the answer to initialize, and the first session state it reports.
SIGNS_OF_A_RUN: dict[str, tuple[dict[str, Any], str | None]] = {
    "field": (DEFERRED, None),
    # What Claude Code 2.1.337 sends.
    "running-at-connect": (RUNNING_AT_CONNECT, "running"),
    "requires-action-at-connect": (
        {"commands": [], "session_state": "requires_action"},
        "requires_action",
    ),
    "running-at-connect-only": (RUNNING_AT_CONNECT, None),
    "state-message-only": (NOT_DEFERRED, "running"),
}


class TestEmptyPromptStream:
    @pytest.mark.parametrize("backend", ["asyncio", "trio"])
    @pytest.mark.parametrize("sign", list(SIGNS_OF_A_RUN))
    def test_input_stays_open_until_the_deferred_call_has_run(
        self, sign: str, backend: str
    ) -> None:
        init_reply, first_state = SIGNS_OF_A_RUN[sign]
        cli, messages = _run(
            init_reply, _hooks(), backend=backend, first_state=first_state
        )

        assert cli.events == ["call answered", "result end_turn", "input closed"]
        assert cli.open_when_result_sent is True
        assert _stop_reasons(messages) == ["end_turn"]

    @pytest.mark.parametrize("sign", ["field", "running-at-connect"])
    def test_client_keeps_input_open_until_the_deferred_call_has_run(
        self, sign: str
    ) -> None:
        init_reply, first_state = SIGNS_OF_A_RUN[sign]
        cli, messages = _run(
            init_reply, _hooks(), use_client=True, first_state=first_state
        )

        assert cli.events[:2] == ["call answered", "result end_turn"]
        assert cli.open_when_result_sent is True
        if first_state is None:
            assert cli.events[2:] == ["input closed"]
        # Otherwise the run ends at the "idle" after the result, but
        # receive_response() returns at the result, and disconnect() can close
        # the CLI before the stream has closed stdin.
        assert _stop_reasons(messages) == ["end_turn"]

    @pytest.mark.parametrize("callback", ["hooks", "can_use_tool", "sdk_mcp_server"])
    def test_hooks_can_use_tool_and_sdk_mcp_each_keep_it_open(
        self, callback: str
    ) -> None:
        async def allow_tool(*_: Any) -> PermissionResultAllow:
            return PermissionResultAllow()

        options, request = {
            "hooks": (_hooks(), HOOK_REQUEST),
            "can_use_tool": ({"can_use_tool": allow_tool}, PERMISSION_REQUEST),
            "sdk_mcp_server": (
                {"mcp_servers": {"tools": create_sdk_mcp_server("tools")}},
                MCP_REQUEST,
            ),
        }[callback]
        cli, messages = _run(DEFERRED, options, request=request)

        assert cli.events == ["call answered", "result end_turn", "input closed"]
        assert _stop_reasons(messages) == ["end_turn"]

    @pytest.mark.parametrize(
        ("init_reply", "first_state"),
        [
            (NOT_DEFERRED, None),
            ({"commands": [], "resumes_deferred_tool": False}, None),
            ({"commands": [], "resumes_deferred_tool": "true"}, None),
            ({"commands": [], "session_state": "idle"}, None),
            (NOT_DEFERRED, "idle"),
            ({"commands": [], "session_state": "unknown"}, None),
        ],
        ids=[
            "nothing",
            "field-false",
            "field-not-a-bool",
            "idle-at-connect",
            "idle-message",
            "unknown-state",
        ],
    )
    def test_without_a_sign_of_a_run_input_closes_at_once(
        self, init_reply: dict[str, Any], first_state: str | None
    ) -> None:
        cli, messages = _run(init_reply, _hooks(), first_state=first_state)

        assert cli.events == ["input closed", "result tool_deferred"]
        assert _stop_reasons(messages) == ["tool_deferred"]

    @pytest.mark.parametrize("sign", ["field", "running-at-connect"])
    def test_without_hooks_can_use_tool_or_sdk_mcp_input_closes_at_once(
        self, sign: str
    ) -> None:
        init_reply, first_state = SIGNS_OF_A_RUN[sign]
        cli, messages = _run(init_reply, {}, asks_app=False, first_state=first_state)

        assert cli.events == ["input closed", "result end_turn"]
        assert _stop_reasons(messages) == ["end_turn"]

    @pytest.mark.parametrize("sign", ["field", "running-at-connect"])
    def test_run_that_ended_before_the_stream_did_closes_input_then(
        self, sign: str
    ) -> None:
        init_reply, first_state = SIGNS_OF_A_RUN[sign]
        cli, messages = _run(
            init_reply, _hooks(), end_stream_after_result=True, first_state=first_state
        )

        assert cli.events == ["call answered", "result end_turn", "input closed"]
        assert _stop_reasons(messages) == ["end_turn"]

    @pytest.mark.parametrize(
        "sign", ["field", "running-at-connect-only", "running-at-connect"]
    )
    def test_prompt_that_cannot_be_encoded_after_the_run_closes_input(
        self, sign: str
    ) -> None:
        init_reply, first_state = SIGNS_OF_A_RUN[sign]
        cli, messages = _run(
            init_reply,
            _hooks(),
            bad_prompt_after_result=True,
            first_state=first_state,
        )

        assert cli.events == ["call answered", "result end_turn", "input closed"]
        assert _stop_reasons(messages) == ["end_turn"]

    @pytest.mark.parametrize("backend", ["asyncio", "trio"])
    def test_idle_with_no_result_ends_the_wait(self, backend: str) -> None:
        cli, messages = _run(
            RUNNING_AT_CONNECT,
            _hooks(),
            backend=backend,
            first_state="running",
            idle_without_result="after",
        )

        assert cli.events == ["idle", "input closed"]
        assert _stop_reasons(messages) == []

    @pytest.mark.parametrize(
        "init_reply",
        [RUNNING_AT_CONNECT, DEFERRED],
        ids=["running-at-connect", "field"],
    )
    def test_idle_read_before_the_stream_ended_closes_input_at_once(
        self, init_reply: dict[str, Any]
    ) -> None:
        cli, messages = _run(
            init_reply,
            _hooks(),
            first_state="running",
            idle_without_result="before",
        )

        assert cli.events == ["idle", "input closed"]
        assert _stop_reasons(messages) == []


class TestPromptWritten:
    @pytest.mark.parametrize(
        "init_reply", [DEFERRED, NOT_DEFERRED], ids=["field", "no-field"]
    )
    def test_input_stays_open_until_the_result(
        self, init_reply: dict[str, Any]
    ) -> None:
        cli, messages = _run(init_reply, _hooks(), prompts=1)

        assert cli.events == ["call answered", "result end_turn", "input closed"]
        assert cli.open_when_result_sent is True
        assert _stop_reasons(messages) == ["end_turn"]

    def test_idle_before_the_result_does_not_end_the_wait(self) -> None:
        # A written prompt is owed a result, so an "idle" before it doesn't
        # close stdin ahead of the prompt's own requests.
        cli, messages = _run(
            NOT_DEFERRED, _hooks(), prompts=1, idle_before_request=True
        )

        assert cli.events == [
            "idle",
            "call answered",
            "result end_turn",
            "input closed",
        ]
        assert _stop_reasons(messages) == ["end_turn"]

    @pytest.mark.parametrize("first_state", [None, "running"])
    def test_prompt_that_cannot_be_encoded_after_the_result_closes_input(
        self, first_state: str | None
    ) -> None:
        cli, messages = _run(
            NOT_DEFERRED,
            _hooks(),
            prompts=1,
            bad_prompt_after_result=True,
            first_state=first_state,
        )

        assert cli.events == ["call answered", "result end_turn", "input closed"]
        assert _stop_reasons(messages) == ["end_turn"]

    @pytest.mark.parametrize("backend", ["asyncio", "trio"])
    @pytest.mark.parametrize("first_state", [None, "running"])
    def test_write_failure_after_result_closes_input(
        self, backend: str, first_state: str | None
    ) -> None:
        class _FailSecondWriteCli(_ResumedCli):
            def __init__(self) -> None:
                super().__init__(NOT_DEFERRED, stream_done, first_state=first_state)
                self._user_writes = 0

            async def write(self, data: str) -> None:
                for line in data.splitlines():
                    if json.loads(line)["type"] == "user":
                        self._user_writes += 1
                        if self._user_writes == 2:
                            raise CLIConnectionError("stdin closed")
                await super().write(data)

        stream_done = anyio.Event()
        cli = _FailSecondWriteCli()

        async def prompt_stream() -> AsyncIterator[dict[str, Any]]:
            yield {
                "type": "user",
                "message": {"role": "user", "content": "turn 1"},
                "parent_tool_use_id": None,
                "session_id": "",
            }
            stream_done.set()
            await cli.result_sent.wait()
            await _settle()
            yield {
                "type": "user",
                "message": {"role": "user", "content": "turn 2"},
                "parent_tool_use_id": None,
                "session_id": "",
            }

        async def _test() -> list[Any]:
            opts = ClaudeAgentOptions(resume="session", **_hooks())
            with anyio.fail_after(1.5):
                return [
                    m
                    async for m in query(
                        prompt=prompt_stream(), options=opts, transport=cli
                    )
                ]

        messages = anyio.run(_test, backend=backend)

        assert cli.events == ["call answered", "result end_turn", "input closed"]
        assert _stop_reasons(messages) == ["end_turn"]

    @pytest.mark.parametrize("backend", ["asyncio", "trio"])
    def test_write_failure_while_running_rearms_run_end_ceiling(
        self, backend: str
    ) -> None:
        class _RunningAfterResultCli(Transport):
            def __init__(self) -> None:
                self.events: list[str] = []
                self.result_sent = anyio.Event()
                self._turn1_written = anyio.Event()
                self._input_closed = anyio.Event()
                self._user_writes = 0
                self._send, self._receive = anyio.create_memory_object_stream[
                    dict[str, Any]
                ](max_buffer_size=16)

            async def connect(self) -> None:
                pass

            def is_ready(self) -> bool:
                return True

            async def write(self, data: str) -> None:
                for line in data.splitlines():
                    frame = json.loads(line)
                    if (
                        frame["type"] == "control_request"
                        and frame["request"]["subtype"] == "initialize"
                    ):
                        await self._send.send(
                            {
                                "type": "control_response",
                                "response": {
                                    "subtype": "success",
                                    "request_id": frame["request_id"],
                                    "response": RUNNING_AT_CONNECT,
                                },
                            }
                        )
                    elif frame["type"] == "user":
                        self._user_writes += 1
                        if self._user_writes == 1:
                            self._turn1_written.set()
                        elif self._user_writes == 2:
                            raise CLIConnectionError("stdin closed")

            async def end_input(self) -> None:
                self.events.append("input closed")
                self._input_closed.set()

            async def close(self) -> None:
                self._input_closed.set()

            def read_messages(self) -> AsyncIterator[dict[str, Any]]:
                return self._run()

            async def _run(self) -> AsyncIterator[dict[str, Any]]:
                yield await self._receive.receive()
                yield _state("running")
                await self._turn1_written.wait()
                await _settle()
                self.events.append("result end_turn")
                self.result_sent.set()
                yield _result("end_turn")
                await self._input_closed.wait()

        cli = _RunningAfterResultCli()

        async def prompt_stream() -> AsyncIterator[dict[str, Any]]:
            yield {
                "type": "user",
                "message": {"role": "user", "content": "turn 1"},
                "parent_tool_use_id": None,
                "session_id": "",
            }
            await cli.result_sent.wait()
            await _settle()
            yield {
                "type": "user",
                "message": {"role": "user", "content": "turn 2"},
                "parent_tool_use_id": None,
                "session_id": "",
            }

        async def _test() -> list[Any]:
            opts = ClaudeAgentOptions(
                resume="session",
                env={"CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS": "100"},
                **_hooks(),
            )
            with anyio.fail_after(1.5):
                return [
                    m
                    async for m in query(
                        prompt=prompt_stream(), options=opts, transport=cli
                    )
                ]

        messages = anyio.run(_test, backend=backend)

        assert cli.events == ["result end_turn", "input closed"]
        assert _stop_reasons(messages) == ["end_turn"]

    @pytest.mark.parametrize("backend", ["asyncio", "trio"])
    @pytest.mark.parametrize("mid_write_event", ["result", "idle"])
    def test_write_failure_preserves_concurrent_read_updates(
        self, backend: str, mid_write_event: str
    ) -> None:
        class _ConcurrentMidWriteCli(Transport):
            def __init__(self) -> None:
                self.events: list[str] = []
                self.turn1_ready = anyio.Event()
                self.write2_started = anyio.Event()
                self.write2_may_fail = anyio.Event()
                self.write2_failed = anyio.Event()
                self._turn1_written = anyio.Event()
                self._input_closed = anyio.Event()
                self._user_writes = 0
                self._send, self._receive = anyio.create_memory_object_stream[
                    dict[str, Any]
                ](max_buffer_size=16)

            async def connect(self) -> None:
                pass

            def is_ready(self) -> bool:
                return True

            async def write(self, data: str) -> None:
                for line in data.splitlines():
                    frame = json.loads(line)
                    if (
                        frame["type"] == "control_request"
                        and frame["request"]["subtype"] == "initialize"
                    ):
                        await self._send.send(
                            {
                                "type": "control_response",
                                "response": {
                                    "subtype": "success",
                                    "request_id": frame["request_id"],
                                    "response": RUNNING_AT_CONNECT,
                                },
                            }
                        )
                    elif frame["type"] == "user":
                        self._user_writes += 1
                        if self._user_writes == 1:
                            self._turn1_written.set()
                        elif self._user_writes == 2:
                            self.write2_started.set()
                            await self.write2_may_fail.wait()
                            await _settle()
                            self.write2_failed.set()
                            raise CLIConnectionError("stdin closed")

            async def end_input(self) -> None:
                self.events.append("input closed")
                self._input_closed.set()

            async def close(self) -> None:
                self._input_closed.set()

            def read_messages(self) -> AsyncIterator[dict[str, Any]]:
                return self._run()

            async def _run(self) -> AsyncIterator[dict[str, Any]]:
                yield await self._receive.receive()
                yield _state("running")
                await self._turn1_written.wait()
                await _settle()
                if mid_write_event == "result":
                    # Turn 1 result arrives while turn 2 write() is suspended,
                    # then idle arrives after write() raises.
                    self.turn1_ready.set()
                    await self.write2_started.wait()
                    self.events.append("result end_turn")
                    yield _result("end_turn")
                    self.write2_may_fail.set()
                    await self.write2_failed.wait()
                    await _settle()
                    self.events.append("idle")
                    yield _state("idle")
                else:
                    # Turn 1 result arrived while running; idle lands while
                    # turn 2 write() is suspended before write() raises.
                    self.events.append("result end_turn")
                    yield _result("end_turn")
                    self.turn1_ready.set()
                    await self.write2_started.wait()
                    self.events.append("idle")
                    yield _state("idle")
                    self.write2_may_fail.set()
                await self._input_closed.wait()

        cli = _ConcurrentMidWriteCli()

        async def prompt_stream() -> AsyncIterator[dict[str, Any]]:
            yield {
                "type": "user",
                "message": {"role": "user", "content": "turn 1"},
                "parent_tool_use_id": None,
                "session_id": "",
            }
            await cli.turn1_ready.wait()
            await _settle()
            yield {
                "type": "user",
                "message": {"role": "user", "content": "turn 2"},
                "parent_tool_use_id": None,
                "session_id": "",
            }

        async def _test() -> list[Any]:
            opts = ClaudeAgentOptions(resume="session", **_hooks())
            with anyio.fail_after(1.5):
                return [
                    m
                    async for m in query(
                        prompt=prompt_stream(), options=opts, transport=cli
                    )
                ]

        messages = anyio.run(_test, backend=backend)

        assert cli.events == ["result end_turn", "idle", "input closed"]
        assert _stop_reasons(messages) == ["end_turn"]
