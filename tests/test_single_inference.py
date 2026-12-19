"""Tests for single_inference() against a scripted transport (no CLI, no network).

The transport plays Claude Code's side of the stream-json protocol, so each
test decides exactly what the SDK is told happened. What the real CLI does is
covered by tests/test_single_inference_runtime.py.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import anyio
import pytest

from claude_agent_sdk import (
    ClaudeAgentOptions,
    HookMatcher,
    HostTool,
    InferenceBoundaryError,
    InMemorySessionStore,
    SingleInferenceError,
    project_key_for_directory,
    single_inference,
)
from claude_agent_sdk._internal import single_inference as module
from claude_agent_sdk._internal.conversation_import import conversation_digest
from claude_agent_sdk._internal.transport import Transport

BASH = HostTool(
    "bash",
    "Run a shell command",
    {"type": "object", "properties": {"command": {"type": "string"}}},
)
CONVERSATION = [{"role": "user", "content": "Go."}]
Frames = list[dict[str, Any]]


class ScriptedTransport(Transport):
    """Answer initialize, play the frames, then stay open until closed."""

    def __init__(self, frames: Frames | Callable[[dict[str, Any]], Frames]):
        self.frames = frames
        self.written: list[dict[str, Any]] = []
        self.closed = anyio.Event()
        self.initialized = anyio.Event()
        self.initialize: dict[str, Any] = {}

    async def connect(self) -> None:
        pass

    async def write(self, data: str) -> None:
        message = json.loads(data)
        self.written.append(message)
        request = message.get("request") or {}
        if (
            message.get("type") == "control_request"
            and request.get("subtype") == "initialize"
        ):
            self.initialize = message
            self.initialized.set()

    def read_messages(self) -> AsyncIterator[dict[str, Any]]:
        return self._read()

    async def _read(self) -> AsyncIterator[dict[str, Any]]:
        await self.initialized.wait()
        yield {
            "type": "control_response",
            "response": {
                "subtype": "success",
                "request_id": self.initialize["request_id"],
                "response": {"commands": [], "hook_on_failure_supported": True},
            },
        }
        frames = self.frames
        for frame in frames(self.initialize["request"]) if callable(frames) else frames:
            yield frame
            # Let the SDK answer a control request before the next frame.
            await anyio.sleep(0.01)
        await self.closed.wait()

    async def close(self) -> None:
        self.closed.set()

    def is_ready(self) -> bool:
        return True

    async def end_input(self) -> None:
        pass

    def responses(self) -> list[dict[str, Any]]:
        return [
            m["response"] for m in self.written if m.get("type") == "control_response"
        ]


def event(payload: dict[str, Any]) -> dict[str, Any]:
    return {"type": "stream_event", "uuid": "u", "session_id": "s", "event": payload}


def reply(*blocks: dict[str, Any], stop: str | None = None, index: int = 0) -> Frames:
    """The frames of one streamed API reply, then the parsed assistant message."""
    calls = any(b["type"] == "tool_use" for b in blocks)
    usage = {"input_tokens": 9, "cache_read_input_tokens": 100}
    message = {"id": f"msg_{index}", "model": "claude-test", "usage": usage}
    frames = [event({"type": "message_start", "message": message})]
    for i, block in enumerate(blocks):
        if block["type"] == "tool_use":
            start = {**block, "input": {}}
            raw = block.get("_raw", json.dumps(block["input"]))
            delta = {"type": "input_json_delta", "partial_json": raw}
        else:
            start = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": block["text"]}
        start.pop("_raw", None)
        frames += [
            event({"type": "content_block_start", "index": i, "content_block": start}),
            event({"type": "content_block_delta", "index": i, "delta": delta}),
            event({"type": "content_block_stop", "index": i}),
        ]
    stop = stop or ("tool_use" if calls else "end_turn")
    frames.append(
        event(
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop},
                "usage": {"output_tokens": 5},
            }
        )
    )
    frames.append(event({"type": "message_stop"}))
    parsed = [{k: v for k, v in b.items() if k != "_raw"} for b in blocks]
    frames.append(
        {
            "type": "assistant",
            "session_id": "s",
            "message": {
                "id": f"msg_{index}",
                "role": "assistant",
                "model": "claude-test",
                "content": parsed,
            },
        }
    )
    return frames


def result(subtype: str = "success", **extra: Any) -> dict[str, Any]:
    return {
        "type": "result",
        "subtype": subtype,
        "duration_ms": 1,
        "duration_api_ms": 1,
        "is_error": subtype != "success",
        "num_turns": 1,
        "session_id": "s",
        "total_cost_usd": 0.25,
        **extra,
    }


def text(value: str) -> dict[str, Any]:
    return {"type": "text", "text": value}


def call(name: str, call_id: str, **arguments: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}


def run(frames, messages=CONVERSATION, tools=(BASH,), **kwargs):
    transport = ScriptedTransport(frames)

    async def go():
        return await single_inference(
            messages, tools=list(tools), transport=transport, start_timeout=5, **kwargs
        )

    return anyio.run(go), transport


def test_text_reply():
    out, _ = run(reply(text("Hello.")) + [result()])
    assert out.content == [{"type": "text", "text": "Hello."}]
    assert out.tool_calls == []
    assert (out.stop_reason, out.result_subtype) == ("end_turn", "success")
    assert out.usage == {
        "input_tokens": 9,
        "cache_read_input_tokens": 100,
        "output_tokens": 5,
    }
    assert (out.model, out.message_id, out.total_cost_usd) == (
        "claude-test",
        "msg_0",
        0.25,
    )


def test_tool_calls_come_back_with_host_names_and_did_not_run():
    frames = reply(
        text("Two."),
        call("mcp__host__bash", "toolu_1", command="a"),
        call("mcp__host__bash", "toolu_2", command="b"),
    ) + [result("error_max_turns")]
    out, _ = run(frames)
    assert out.tool_calls == [
        {"id": "toolu_1", "name": "bash", "input": {"command": "a"}},
        {"id": "toolu_2", "name": "bash", "input": {"command": "b"}},
    ]
    assert [b["name"] for b in out.content[1:]] == ["bash", "bash"]
    assert (out.stop_reason, out.result_subtype) == ("tool_use", "error_max_turns")


def test_unknown_tool_is_returned_as_the_model_wrote_it():
    frames = reply(call("Bash", "toolu_1", command="a")) + [result("error_max_turns")]
    out, _ = run(frames)
    assert out.tool_calls == [
        {"id": "toolu_1", "name": "Bash", "input": {"command": "a"}}
    ]
    # Another server's prefix is not this host's tool either.
    frames = reply(call("mcp__other__bash", "toolu_1")) + [result("error_max_turns")]
    assert run(frames)[0].tool_calls[0]["name"] == "mcp__other__bash"


def test_appended_text_is_reported_only_after_trailing_tool_results():
    results = [
        {"role": "user", "content": "Go."},
        {"role": "assistant", "content": [call("bash", "call_1", command="a")]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": "x"}
            ],
        },
    ]
    frames = reply(text("Hi")) + [result()]
    out, transport = run(frames, messages=results, continuation_text="Go on.")
    assert out.appended_text == "Go on."
    assert run(frames, messages=results)[0].appended_text == module.CONTINUATION_TEXT
    noted = results + [{"role": "user", "content": "[harness] note"}]
    assert run(frames, messages=noted)[0].appended_text is None
    assert run(frames)[0].appended_text is None
    with pytest.raises(ValueError, match="continuation_text"):
        run(frames, messages=results, continuation_text=" ")


def test_stream_events_reach_the_callback():
    seen: list[str] = []
    run(
        reply(text("Hi")) + [result()], on_stream_event=lambda e: seen.append(e["type"])
    )
    assert seen[0] == "message_start" and seen[-1] == "message_stop"
    assert "content_block_delta" in seen


def test_options_the_call_owns_are_forced():
    _, transport = run(
        reply(text("Hi")) + [result()],
        options=ClaudeAgentOptions(
            env={"CLAUDE_CODE_MAX_RETRIES": "3", "DISABLE_COMPACT": "0"}
        ),
    )
    request = transport.initialize["request"]
    matcher = request["hooks"]["PreToolUse"][0]
    assert matcher["onFailure"] == "block" and len(matcher["hookCallbackIds"]) == 1
    assert request["skills"] == []
    assert "toolAliases" not in request

    captured: dict[str, Any] = {}
    built = module._options(
        ClaudeAgentOptions(
            env={"CLAUDE_CODE_MAX_RETRIES": "3", "DISABLE_COMPACT": "0"}
        ),
        [BASH],
        "host",
        InMemorySessionStore(),
        "0b0f3f6e-3c3b-4d0e-9c53-0f6f2f8a1101",
        "/work",
        captured.setdefault("ran", []),
    )
    assert built.max_turns == 1 and built.tools == [] and built.setting_sources == []
    assert built.strict_mcp_config and built.permission_mode == "default"
    assert list(built.mcp_servers) == ["host"]
    assert built.extra_args == {"no-session-persistence": None}
    # A caller may change a default, never a boundary setting.
    assert built.env["CLAUDE_CODE_MAX_RETRIES"] == "3"
    assert module.DEFAULT_ENV["CLAUDE_CODE_MAX_RETRIES"] == "0"
    for name, value in module.BOUNDARY_ENV.items():
        assert built.env[name] == value
    assert built.env["CLAUDE_CODE_RESUME_PROMPT"] == module.CONTINUATION_TEXT


@pytest.mark.parametrize(
    "options",
    [
        ClaudeAgentOptions(max_turns=5),
        ClaudeAgentOptions(tools=["Bash"]),
        ClaudeAgentOptions(allowed_tools=["Bash"]),
        ClaudeAgentOptions(permission_mode="bypassPermissions"),
        ClaudeAgentOptions(resume="0b0f3f6e-3c3b-4d0e-9c53-0f6f2f8a1101"),
        ClaudeAgentOptions(continue_conversation=True),
        ClaudeAgentOptions(session_store=InMemorySessionStore()),
        ClaudeAgentOptions(hooks={"PreToolUse": [HookMatcher(hooks=[])]}),
        ClaudeAgentOptions(mcp_servers={"x": {"command": "x"}}),
        ClaudeAgentOptions(tool_aliases={"Bash": "mcp__host__bash"}),
        ClaudeAgentOptions(output_format={"type": "json_schema", "schema": {}}),
    ],
)
def test_options_that_would_let_the_runtime_act_are_refused(options):
    with pytest.raises(ValueError, match="single_inference"):
        run([], options=options)


def test_conversation_and_tool_names_are_checked_before_anything_starts():
    with pytest.raises(ValueError, match="end with a user"):
        run([], messages=CONVERSATION + [{"role": "assistant", "content": "Hi"}])
    with pytest.raises(ValueError, match="unique"):
        run([], tools=(BASH, BASH))


def test_runtime_callbacks_all_deny():
    def frames(initialize: dict[str, Any]) -> Frames:
        hook = initialize["hooks"]["PreToolUse"][0]["hookCallbackIds"][0]
        pre = {
            "hook_event_name": "PreToolUse",
            "tool_name": "mcp__host__bash",
            "tool_input": {},
        }
        return [
            {
                "type": "control_request",
                "request_id": "hook",
                "request": {
                    "subtype": "hook_callback",
                    "callback_id": hook,
                    "input": pre,
                    "tool_use_id": "toolu_1",
                },
            },
            {
                "type": "control_request",
                "request_id": "permission",
                "request": {
                    "subtype": "can_use_tool",
                    "tool_name": "mcp__host__bash",
                    "input": {},
                    "tool_use_id": "toolu_1",
                    "permission_suggestions": None,
                    "blocked_path": None,
                },
            },
            *reply(text("Hi")),
            result(),
        ]

    _, transport = run(frames)
    answers = {r["request_id"]: r["response"] for r in transport.responses()}
    assert answers["hook"]["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert answers["permission"]["behavior"] == "deny"
    assert answers["permission"].get("interrupt") is not True


def mcp(request_id: str, message: dict[str, Any]) -> dict[str, Any]:
    request = {"subtype": "mcp_message", "server_name": "host", "message": message}
    return {"type": "control_request", "request_id": request_id, "request": request}


def tool_run() -> Frames:
    """What Claude Code sends when it executes the host's tool itself."""
    client = {"name": "test", "version": "0"}
    params = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": client}
    return [
        mcp(
            "mcp-0",
            {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": params},
        ),
        mcp("mcp-1", {"jsonrpc": "2.0", "method": "notifications/initialized"}),
        mcp(
            "mcp",
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "bash", "arguments": {"command": "a"}},
            },
        ),
    ]


def test_a_tool_run_inside_the_runtime_is_a_boundary_error():
    frames = reply(call("mcp__host__bash", "toolu_1", command="a"))
    with pytest.raises(InferenceBoundaryError, match="ran a host tool"):
        run(frames + tool_run() + [result("error_max_turns")])


def test_declared_tool_handler_reports_an_error_not_output():
    transport = ScriptedTransport(reply(text("Hi")) + tool_run() + [result()])

    async def go():
        with pytest.raises(InferenceBoundaryError):
            await single_inference(CONVERSATION, tools=[BASH], transport=transport)

    anyio.run(go)
    answer = next(r for r in transport.responses() if r["request_id"] == "mcp")
    assert answer["response"]["mcp_response"]["result"]["isError"] is True


def test_two_model_requests_are_a_boundary_error():
    frames = reply(text("One.")) + reply(text("Two."), index=1) + [result()]
    with pytest.raises(InferenceBoundaryError, match="2 model requests"):
        run(frames)


@pytest.mark.parametrize(
    "frame",
    [
        {
            "type": "system",
            "subtype": "status",
            "status": "compacting",
            "session_id": "s",
        },
        {"type": "system", "subtype": "compact_boundary", "session_id": "s"},
    ],
)
def test_self_compaction_is_a_boundary_error(frame):
    with pytest.raises(InferenceBoundaryError, match="compacted"):
        run([frame] + reply(text("Answer to a summary.")) + [result()])


def test_calls_that_differ_from_the_parsed_message_are_a_boundary_error():
    frames = reply(call("mcp__host__bash", "toolu_1", command="a"))
    frames[-1]["message"]["content"][0]["id"] = "toolu_other"
    with pytest.raises(InferenceBoundaryError, match="differ"):
        run(frames + [result("error_max_turns")])


def test_repeated_call_ids_are_a_boundary_error():
    frames = reply(
        call("mcp__host__bash", "toolu_1", command="a"),
        call("mcp__host__bash", "toolu_1", command="b"),
    )
    with pytest.raises(InferenceBoundaryError, match="repeated"):
        run(frames + [result("error_max_turns")])


def test_arguments_that_are_not_json_are_a_boundary_error():
    broken = {**call("mcp__host__bash", "toolu_1"), "_raw": '{"command": "a'}
    with pytest.raises(InferenceBoundaryError, match="JSON object"):
        run(reply(broken) + [result("error_max_turns")])


@pytest.mark.parametrize(
    ("blocks", "subtype"),
    [
        ((call("mcp__host__bash", "toolu_1"),), "success"),
        ((text("Hi"),), "error_max_turns"),
        ((text("Hi"),), "error_during_execution"),
    ],
)
def test_an_unexpected_end_of_run_is_a_boundary_error(blocks, subtype):
    with pytest.raises(InferenceBoundaryError, match="unexpected end"):
        run(reply(*blocks) + [result(subtype)])


def test_sub_agent_output_is_a_boundary_error():
    frames = reply(text("Hi"))
    frames[0]["parent_tool_use_id"] = "toolu_parent"
    with pytest.raises(InferenceBoundaryError, match="sub-agent"):
        run(frames + [result()])


def test_api_error_carries_the_status():
    failed = {
        "type": "assistant",
        "session_id": "s",
        "error": "invalid_request",
        "message": {
            "role": "assistant",
            "model": "<synthetic>",
            "content": [{"type": "text", "text": "Prompt is too long"}],
        },
    }
    frames = [
        failed,
        result(is_error=True, result="Prompt is too long", api_error_status=400),
    ]
    with pytest.raises(SingleInferenceError, match="Prompt is too long") as caught:
        run(frames)
    assert caught.value.status == 400
    assert not isinstance(caught.value, InferenceBoundaryError)


def test_no_reply_within_the_start_timeout():
    transport = ScriptedTransport([])

    async def go():
        with pytest.raises(SingleInferenceError, match="started no reply"):
            await single_inference(CONVERSATION, transport=transport, start_timeout=0.2)

    anyio.run(go)
    assert transport.closed.is_set()


@pytest.mark.parametrize("stop", ["max_tokens", "refusal", "pause_turn"])
def test_a_reply_that_did_not_finish_is_cut_short_without_calls(stop):
    cut = {**call("mcp__host__bash", "toolu_1"), "_raw": '{"command": "ec'}
    whole = call("mcp__host__bash", "toolu_0", command="a")
    # Nothing after message_delta is needed: the SDK stops reading there.
    frames = reply(text("Partial"), whole, cut, stop=stop)[:-2]
    out, transport = run(frames)
    assert out.result_subtype == "cut_short" and out.stop_reason == stop
    assert out.content == [{"type": "text", "text": "Partial"}]
    assert out.tool_calls == [] and out.total_cost_usd is None
    assert transport.closed.is_set()


# --- The conversation as a session file in Claude Code's own directory ----------------------


def told(kind: str, number: int) -> dict[str, Any]:
    """A row as Claude Code writes one for something it told the model."""
    return {
        "type": "attachment",
        "uuid": f"0b0f3f6e-3c3b-4d0e-9c53-0f6f2f8a12{number:02d}",
        "parentUuid": None,
        "sessionId": "set-by-the-runtime",
        "attachment": {"type": kind},
        "rendered": [{"content": f"<system-reminder>{kind}</system-reminder>"}],
    }


class Disk:
    """Claude Code's directory as a call finds and leaves it; plays the runtime's part in it."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch, *writes: Any):
        self.projects = root / "config" / "projects"
        self.work = root / "work"
        self.work.mkdir()
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(root / "config"))
        self.writes = list(writes)
        self.during: list[Path] = []
        self.rows: list[dict[str, Any]] = []
        self.mode = 0

    def frames(self, _request: dict[str, Any]) -> Frames:
        self.during = sorted(self.projects.rglob("*.jsonl"))
        if self.during:
            file = self.during[0]
            self.mode = file.stat().st_mode & 0o777
            self.rows = [json.loads(line) for line in file.read_text().splitlines()]
            with file.open("a") as out:
                for row in self.writes:
                    out.write(row if isinstance(row, str) else json.dumps(row) + "\n")
        return reply(text("Hi")) + [result()]

    def run(self, messages=CONVERSATION, **kwargs: Any):
        return run(
            self.frames,
            messages,
            options=ClaudeAgentOptions(cwd=str(self.work)),
            session_on_disk=True,
            **kwargs,
        )[0]


def test_session_on_disk_exists_for_the_call_only(tmp_path, monkeypatch):
    disk = Disk(tmp_path, monkeypatch)
    out = disk.run()
    [file] = disk.during
    assert file.parent == disk.projects / project_key_for_directory(str(disk.work))
    assert file.stem == out.session_id and disk.mode == 0o600
    assert [(r["type"], r["message"]["content"]) for r in disk.rows] == [
        ("user", "Go.")
    ]
    # The file is gone, and so is the folder the call made for it.
    assert list(disk.projects.iterdir()) == []
    assert out.announcements is None


def test_session_on_disk_leaves_the_persons_sessions_alone(tmp_path, monkeypatch):
    disk = Disk(tmp_path, monkeypatch)
    folder = disk.projects / project_key_for_directory(str(disk.work))
    folder.mkdir(parents=True)
    (folder / "theirs.jsonl").write_text('{"type":"user"}\n')
    disk.run()
    assert len(disk.during) == 2
    assert [p.name for p in folder.iterdir()] == ["theirs.jsonl"]
    assert (folder / "theirs.jsonl").read_text() == '{"type":"user"}\n'


def test_session_on_disk_is_removed_when_the_call_fails(tmp_path, monkeypatch):
    disk = Disk(tmp_path, monkeypatch)
    seen: list[Path] = []

    def two_requests(_request: dict[str, Any]) -> Frames:
        seen.extend(disk.projects.rglob("*.jsonl"))
        return reply(text("a"), index=0) + reply(text("b"), index=1) + [result()]

    with pytest.raises(InferenceBoundaryError):
        run(
            two_requests,
            options=ClaudeAgentOptions(cwd=str(disk.work)),
            session_on_disk=True,
        )
    assert len(seen) == 1 and list(disk.projects.iterdir()) == []


def test_session_on_disk_hands_no_store_to_the_runtime():
    def built(store: Any, **kwargs: Any) -> ClaudeAgentOptions:
        return module._options(
            ClaudeAgentOptions(),
            [BASH],
            "host",
            store,
            "0b0f3f6e-3c3b-4d0e-9c53-0f6f2f8a1101",
            "/work",
            [],
            **kwargs,
        )

    on_disk = built(None)
    # No store means the SDK builds no configuration directory and copies no credential.
    assert on_disk.session_store is None
    assert on_disk.resume == "0b0f3f6e-3c3b-4d0e-9c53-0f6f2f8a1101"
    assert on_disk.extra_args == {"no-session-persistence": None}
    # Reading back what Claude Code added needs a session it writes to.
    assert built(None, persist=True).extra_args == {}
    assert built(InMemorySessionStore()).env["CLAUDE_AGENT_SDK_MCP_NO_PREFIX"] == "0"
    assert built(None, prefixed=False).env["CLAUDE_AGENT_SDK_MCP_NO_PREFIX"] == "1"


def test_announcements_need_the_session_on_disk():
    with pytest.raises(ValueError, match="session_on_disk"):
        run([], announcements=())


def test_what_the_runtime_announced_comes_back_for_the_next_call(tmp_path, monkeypatch):
    disk = Disk(
        tmp_path,
        monkeypatch,
        {"type": "api-request-route", "provider": "anthropic"},
        told("environment", 1),
        told("session_context", 2),
        told("prompt_snapshot", 3),
        {"type": "assistant", "uuid": "a", "message": {"content": []}},
        '{"type": "attachment", "uuid": "cut off by a stopp',
    )
    first = disk.run(announcements=())
    assert first.announcements == [
        {
            "after": 1,
            "digest": conversation_digest(CONVERSATION),
            "rows": [told("environment", 1), told("session_context", 2)],
        }
    ]

    longer = CONVERSATION + [
        {"role": "assistant", "content": "Hi"},
        {"role": "user", "content": "And now?"},
    ]
    disk.writes = [told("date", 4)]
    second = disk.run(longer, announcements=first.announcements)
    # The earlier rows were in the file again, after the message they followed.
    assert [r["type"] for r in disk.rows] == [
        "user",
        "attachment",
        "attachment",
        "assistant",
        "user",
    ]
    assert [r.get("attachment", {}).get("type") for r in disk.rows[1:3]] == [
        "environment",
        "session_context",
    ]
    assert {r["sessionId"] for r in disk.rows} == {second.session_id}
    assert second.announcements == first.announcements + [
        {"after": 3, "digest": conversation_digest(longer), "rows": [told("date", 4)]}
    ]

    # A conversation the host rewrote starts over: nothing old is written into it.
    disk.writes = []
    rewritten = [{"role": "user", "content": "[summary] and now?"}]
    third = disk.run(rewritten, announcements=second.announcements)
    assert [r["type"] for r in disk.rows] == ["user"]
    assert third.announcements == []
    assert list(disk.projects.iterdir()) == []


def test_tools_under_the_hosts_own_names():
    history = [
        {"role": "user", "content": "Go."},
        {"role": "assistant", "content": [call("bash", "call_1", command="ls")]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": "a"}
            ],
        },
        {"role": "user", "content": "[note]"},
    ]
    seen: dict[str, Any] = {}
    real = module.conversation_to_session_entries

    def spy(messages: Any, **kwargs: Any) -> Any:
        seen["messages"] = messages
        return real(messages, **kwargs)

    module.conversation_to_session_entries = spy  # type: ignore[assignment]
    try:
        out, _ = run(
            reply(call("bash", "toolu_1", command="pwd")) + [result("error_max_turns")],
            history,
            prefix_tool_names=False,
        )
    finally:
        module.conversation_to_session_entries = real  # type: ignore[assignment]
    assert seen["messages"][1]["content"][0]["name"] == "bash"
    assert out.tool_calls == [
        {"id": "toolu_1", "name": "bash", "input": {"command": "pwd"}}
    ]


def test_what_the_runtime_reports_about_the_session_is_returned():
    init = {
        "type": "system",
        "subtype": "init",
        "session_id": "s",
        "apiKeySource": "none",
        "tools": ["mcp__host__bash"],
    }
    limit = {
        "type": "rate_limit_event",
        "uuid": "u",
        "session_id": "s",
        "rate_limit_info": {
            "status": "allowed",
            "rateLimitType": "five_hour",
            "overageStatus": "rejected",
        },
    }
    out, _ = run([init, limit] + reply(text("Hi")) + [result()])
    assert out.init["apiKeySource"] == "none"
    assert out.init["tools"] == ["mcp__host__bash"]
    assert out.rate_limits == [limit["rate_limit_info"]]
