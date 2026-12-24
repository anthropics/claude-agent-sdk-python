"""Tests for single_inference() against a scripted transport (no CLI, no network).

The transport plays Claude Code's side of the stream-json protocol, so each
test decides exactly what the SDK is told happened. What the real CLI does is
covered by tests/test_single_inference_runtime.py.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import anyio
import pytest

from claude_agent_sdk import (
    TESTED_CLAUDE_CODE_VERSIONS,
    ClaudeAgentOptions,
    ClaudeCodeVersionError,
    HookMatcher,
    HostTool,
    InferenceBoundaryError,
    InMemorySessionStore,
    SingleInferenceError,
    claude_code_version,
    project_key_for_directory,
    remove_orphaned_sessions,
    single_inference,
)
from claude_agent_sdk._internal import session_records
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


posix = pytest.mark.skipif(os.name == "nt", reason="signals, and ps for a start time")


class ScriptedTransport(Transport):
    """Answer initialize, play the frames, then stay open until closed."""

    def __init__(self, frames: Frames | Callable[[dict[str, Any]], Frames]):
        self.frames = frames
        self.written: list[dict[str, Any]] = []
        self.closed = anyio.Event()
        self.initialized = anyio.Event()
        self.initialize: dict[str, Any] = {}
        # What else the handshake says (the credential, the version).
        self.info: dict[str, Any] = {}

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
                "response": {
                    "commands": [],
                    "hook_on_failure_supported": True,
                    **self.info,
                },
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


# --- one request, by Claude Code's own budget and its own account of the run ---


def test_claude_code_is_given_a_budget_no_reply_fits_in():
    made = module._options(
        ClaudeAgentOptions(), [BASH], "host", InMemorySessionStore(), "s", ".", []
    )
    assert made.max_budget_usd is not None and 0 < made.max_budget_usd < 1e-6
    with pytest.raises(ValueError, match="max_budget_usd"):
        module._options(
            ClaudeAgentOptions(max_budget_usd=5),
            [BASH],
            "host",
            InMemorySessionStore(),
            "s",
            ".",
            [],
        )


@pytest.mark.parametrize(
    "blocks",
    [
        (text("Hello."),),
        (text("One."), call("mcp__host__bash", "toolu_1", command="a")),
    ],
)
def test_a_run_the_budget_ended_is_a_reply(blocks):
    counted = {"claude-test": {"inputTokens": 9, "cacheReadInputTokens": 100}}
    counted["claude-test"]["outputTokens"] = 5
    frames = reply(*blocks) + [result("error_max_budget_usd", modelUsage=counted)]
    out, _ = run(frames)
    assert out.result_subtype == "error_max_budget_usd"
    assert len(out.tool_calls) == len(blocks) - 1


@pytest.mark.parametrize(
    "counted",
    [
        {"claude-test": {"outputTokens": 5}, "claude-other": {"outputTokens": 1}},
        {"claude-test": {"inputTokens": 9, "outputTokens": 6}},
        {"claude-test": {"inputTokens": 10, "cacheReadInputTokens": 100}},
        {"claude-test": {"cacheCreationInputTokens": 110}},
    ],
    ids=["another model", "more output", "more input", "more cache"],
)
def test_usage_claude_code_counts_beyond_the_reply_is_a_boundary_error(counted):
    # A request beside the reply does not show on the stream, but its tokens do
    # in Claude Code's own account of the run.
    frames = reply(text("Hello.")) + [
        result("error_max_budget_usd", modelUsage=counted)
    ]
    with pytest.raises(InferenceBoundaryError, match="reports"):
        run(frames)


def test_a_stop_reason_is_not_taken_back_by_a_later_delta():
    frames = reply(text("Partial"), stop="end_turn")
    again = event({"type": "message_delta", "delta": {"stop_reason": None}})
    frames.insert(-2, again)
    out, _ = run(frames + [result()])
    assert out.stop_reason == "end_turn"


# --- stopping: asked first, killed if need be, gone either way -----------------


class Process:
    """Claude Code's process as the call sees it: how it was asked to stop, and whether it did."""

    def __init__(self, obeys: bool = True):
        self.pid = 4242
        self.returncode: int | None = None
        self.asked: list[str] = []
        self.obeys = obeys
        self.left = anyio.Event()

    def leave(self, code: int) -> None:
        if self.returncode is None:
            self.returncode = code
            self.left.set()

    def terminate(self) -> None:
        self.asked.append("terminate")
        if self.obeys:
            self.leave(143)

    def kill(self) -> None:
        self.asked.append("kill")
        self.leave(-9)

    async def wait(self) -> int | None:
        await self.left.wait()
        return self.returncode


class Running(ScriptedTransport):
    """A scripted transport with a process behind it, as the real one has."""

    def __init__(self, frames: Any, *, obeys: bool = True, exits: bool = True):
        super().__init__(frames)
        self._process = Process(obeys)
        self.exits = exits

    async def close(self) -> None:
        if self.exits:
            self._process.leave(0)
        await super().close()


def running(transport: Running, **kwargs: Any) -> Any:
    async def go() -> Any:
        return await single_inference(
            CONVERSATION,
            tools=[BASH],
            transport=transport,
            start_timeout=5,
            **kwargs,
        )

    return anyio.run(go)


def cancelled(transport: Running, **kwargs: Any) -> list[Any]:
    """Start a call whose reply never ends, and cancel it."""
    finished: list[Any] = []

    async def go() -> None:
        with anyio.move_on_after(0.3):
            finished.append(
                await single_inference(
                    CONVERSATION,
                    tools=[BASH],
                    transport=transport,
                    start_timeout=5,
                    **kwargs,
                )
            )

    anyio.run(go)
    return finished


UNENDING = reply(text("Slow"))[:3]


def test_a_finished_call_leaves_claude_code_to_exit_by_itself():
    transport = Running(reply(text("Hi")) + [result()])
    seen: list[int] = []
    running(transport, on_process=seen.append)
    assert seen == [4242] and transport._process.asked == []
    assert transport._process.returncode == 0


def test_the_host_knows_the_process_before_the_handshake(tmp_path, monkeypatch):
    # A resumed turn sends its request without waiting for the handshake, so a
    # host stopped (or killed) during it must already know what to stop.
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(
        session_records, "process_started", lambda pid: "Sat Dec 19 10:00:00 2026"
    )
    seen: list[int] = []
    known: list[Any] = []

    class Handshake(Running):
        async def write(self, data: str) -> None:
            if not known:
                notes = (tmp_path / "records").glob("*.runtime")
                known.append((list(seen), [json.loads(n.read_text()) for n in notes]))
            await super().write(data)

    transport = Handshake(reply(text("Hi")) + [result()])
    running(
        transport,
        on_process=seen.append,
        options=ClaudeAgentOptions(cwd=str(tmp_path)),
        session_on_disk=True,
        session_records=tmp_path / "records",
    )
    assert known == [([4242], [{"pid": 4242, "started": "Sat Dec 19 10:00:00 2026"}])]
    assert seen == [4242] and list((tmp_path / "records").iterdir()) == []


def test_a_call_stopped_during_the_handshake_has_stopped_claude_code():
    class Silent(Running):
        async def _read(self) -> AsyncIterator[dict[str, Any]]:
            await self.closed.wait()  # the handshake is never answered
            return
            yield {}

    transport = Silent([], exits=False)
    seen: list[int] = []
    assert cancelled(transport, on_process=seen.append) == []
    assert seen == [4242] and transport._process.returncode is not None


def test_a_cancelled_call_asks_claude_code_to_stop():
    transport = Running(UNENDING)
    assert cancelled(transport) == []
    assert transport._process.asked == ["terminate"]
    assert transport._process.returncode == 143


def test_a_claude_code_that_does_not_stop_when_asked_is_killed():
    transport = Running(UNENDING, obeys=False)
    assert cancelled(transport, stop_timeout=0.05) == []
    assert transport._process.asked == ["terminate", "kill"]
    assert transport._process.returncode == -9


def test_a_call_that_times_out_stops_claude_code_too():
    transport = Running([])

    async def go() -> None:
        await single_inference(
            CONVERSATION, tools=[BASH], transport=transport, start_timeout=0.05
        )

    with pytest.raises(SingleInferenceError, match="started no reply"):
        anyio.run(go)
    assert transport._process.asked == ["terminate"]


def test_a_boundary_error_kills_claude_code_without_asking():
    second = reply(text("Again"), index=1)
    transport = Running(reply(text("One")) + second + [result()])
    with pytest.raises(InferenceBoundaryError, match="2 model requests"):
        running(transport)
    # It ended by itself here; what matters is that it was not left running.
    assert transport._process.returncode is not None
    nested = event({"type": "message_start", "message": {"id": "m", "usage": {}}})
    nested["parent_tool_use_id"] = "toolu_sub"
    transport = Running([nested])
    with pytest.raises(InferenceBoundaryError, match="sub-agent"):
        running(transport)
    assert transport._process.asked == ["kill"]


def test_a_claude_code_that_outlives_its_call_is_killed():
    transport = Running(reply(text("Hi")) + [result()], exits=False)
    out = running(transport)
    assert out.content == [{"type": "text", "text": "Hi"}]
    assert transport._process.asked == ["kill"]


# --- which credential: Claude Code's handshake -------------------------------

ACCOUNT = {"apiKeySource": "none", "tokenSource": "claude.ai", "apiProvider": "x"}


def test_the_handshake_says_which_credential_and_which_version():
    transport = Running(reply(text("Hi")) + [result()])
    transport.info = {"account": ACCOUNT, "claude_code_version": "2.1.353"}
    seen: list[dict[str, Any]] = []
    out = running(transport, on_account=seen.append)
    assert seen == [ACCOUNT] and out.account == ACCOUNT
    assert out.claude_code_version == "2.1.353"
    assert out.claude_code_version in TESTED_CLAUDE_CODE_VERSIONS


# --- which version: only the ones the host accepts ---------------------------


def executable(root: Path, body: str, name: str = "claude") -> Path:
    """Something that stands where the Claude Code executable would."""
    script = root / name
    script.write_text(f"#!{sys.executable}\nimport os, sys, time\n{body}\n")
    script.chmod(0o755)
    return script


@posix
@pytest.mark.parametrize(
    "printed,version",
    [
        ("2.1.353 (Claude Code)", "2.1.353"),
        ("  2.2.0-beta.1 (Claude Code)\n", "2.2.0-beta.1"),
        ("3.0", "3.0"),
        ("Claude Code 2.1.353", None),
        ("v2", None),
        ("", None),
    ],
)
def test_the_executable_is_asked_which_version_it_is(tmp_path, printed, version):
    cli = executable(
        tmp_path,
        f"open({str(tmp_path / 'asked')!r}, 'a').write(repr(sys.argv[1:]) + "
        f"os.environ.get('MARK', '') + '\\n')\nsys.stdout.write({printed!r})",
    )
    assert (
        anyio.run(claude_code_version, cli, {"MARK": " in the call's own"}) == version
    )
    # That flag and nothing else, in the environment the call would have.
    assert (tmp_path / "asked").read_text() == "['--version'] in the call's own\n"


@posix
def test_an_executable_that_cannot_say_its_version_has_none(tmp_path):
    assert anyio.run(claude_code_version, tmp_path / "not-there") is None
    failing = executable(tmp_path, "sys.exit(3)", "failing")
    assert anyio.run(claude_code_version, failing) is None
    slow = executable(
        tmp_path,
        f"open({str(tmp_path / 'pid')!r}, 'w').write(str(os.getpid()))\ntime.sleep(120)",
        "slow",
    )

    async def ask() -> str | None:
        return await claude_code_version(slow, timeout=1.0)

    assert anyio.run(ask) is None
    # And it is not left running behind the question.
    assert session_records.process_started(int((tmp_path / "pid").read_text())) is None


@posix
@pytest.mark.parametrize(
    "printed,said",
    [
        ("9.9.9 (Claude Code)", "Claude Code 9.9.9 is not a version this host accepts"),
        ("who knows", "did not say which version it is"),
    ],
)
def test_a_version_the_host_does_not_accept_is_never_started(
    tmp_path, monkeypatch, printed, said
):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    cli = executable(
        tmp_path,
        f"open({str(tmp_path / 'started')!r}, 'a').write(repr(sys.argv[1:]) + '\\n')\n"
        f"print({printed!r})",
    )

    async def go() -> Any:
        return await single_inference(
            CONVERSATION,
            tools=[BASH],
            options=ClaudeAgentOptions(cli_path=cli, cwd=str(tmp_path)),
            session_on_disk=True,
            session_records=tmp_path / "records",
            accepted_versions=TESTED_CLAUDE_CODE_VERSIONS,
        )

    with pytest.raises(ClaudeCodeVersionError, match=said) as failure:
        anyio.run(go)
    assert failure.value.started is False and failure.value.status is None
    assert failure.value.version == (None if printed == "who knows" else "9.9.9")
    # Asked which version it is, and nothing more: no session, no record, no run.
    assert (tmp_path / "started").read_text() == "['--version']\n"
    assert not (tmp_path / "config").exists() and not (tmp_path / "records").exists()


def test_a_claude_code_that_names_another_version_in_its_handshake_is_stopped():
    transport = Running(reply(text("Hi")) + [result()], exits=False)
    transport.info = {"account": ACCOUNT, "claude_code_version": "9.9.9"}
    seen: list[dict[str, Any]] = []
    with pytest.raises(ClaudeCodeVersionError, match="9.9.9") as failure:
        running(
            transport,
            on_account=seen.append,
            accepted_versions=TESTED_CLAUDE_CODE_VERSIONS,
        )
    # Stopped before the host is asked about the credential, and no reply is used.
    assert failure.value.started is True and failure.value.version == "9.9.9"
    assert seen == [] and transport._process.asked == ["kill"]


def test_a_handshake_that_names_no_version_is_not_an_accepted_one():
    transport = Running(reply(text("Hi")) + [result()], exits=False)
    with pytest.raises(ClaudeCodeVersionError) as failure:
        running(transport, accepted_versions=("2.1.353",))
    assert failure.value.version is None and failure.value.started is True


@pytest.mark.parametrize("accepted", [("2.1.353",), ["9.9.9", "2.1.353"], {"2.1.353"}])
def test_an_accepted_version_answers_as_before(accepted):
    transport = Running(reply(text("Hi")) + [result()])
    transport.info = {"account": ACCOUNT, "claude_code_version": "2.1.353"}
    out = running(transport, accepted_versions=accepted)
    assert out.content == [{"type": "text", "text": "Hi"}]
    assert out.claude_code_version == "2.1.353"


def test_every_version_answers_when_the_host_names_none():
    transport = Running(reply(text("Hi")) + [result()])
    transport.info = {"claude_code_version": "9.9.9"}
    assert running(transport).claude_code_version == "9.9.9"


def test_one_version_is_not_a_collection_of_versions():
    with pytest.raises(ValueError, match="collection"):
        run(reply(text("Hi")) + [result()], accepted_versions="2.1.353")


def test_a_credential_the_host_refuses_stops_claude_code_at_once():
    transport = Running(reply(text("Hi")) + [result()])
    transport.info = {"account": {"apiKeySource": "ANTHROPIC_API_KEY"}}

    def refuse(account: dict[str, Any]) -> None:
        raise SingleInferenceError(f"not with {account['apiKeySource']}")

    with pytest.raises(SingleInferenceError, match="ANTHROPIC_API_KEY") as caught:
        running(transport, on_account=refuse)
    assert transport._process.asked == ["kill"]
    assert caught.value.account == {"apiKeySource": "ANTHROPIC_API_KEY"}


def test_a_handshake_without_an_account_is_still_shown_to_the_host():
    seen: list[dict[str, Any]] = []
    running(Running(reply(text("Hi")) + [result()]), on_account=seen.append)
    assert seen == [{}]


def test_a_failed_call_says_what_the_plan_reported():
    limit = {
        "type": "rate_limit_event",
        "uuid": "u",
        "session_id": "s",
        "rate_limit_info": {"status": "rejected", "rateLimitType": "five_hour"},
    }
    failed = result("error_during_execution", api_error_status=429, errors=["limit"])
    with pytest.raises(SingleInferenceError) as caught:
        run([limit, failed])
    assert caught.value.status == 429
    assert [r["status"] for r in caught.value.rate_limits] == ["rejected"]


# --- the plan's usage, asked beside the request --------------------------------


class Reporting(ScriptedTransport):
    """Also answers Claude Code's usage request: with a report, an error, or not at all."""

    def __init__(self, frames: Frames, report: Any):
        super().__init__(frames)
        self.report = report
        self.asked = anyio.Event()
        self.usage_request: dict[str, Any] = {}

    async def write(self, data: str) -> None:
        await super().write(data)
        message = json.loads(data)
        if (message.get("request") or {}).get("subtype") == "get_usage":
            self.usage_request = message
            self.asked.set()

    async def _read(self) -> AsyncIterator[dict[str, Any]]:
        inner = super()._read()
        yield await inner.__anext__()  # the handshake
        with anyio.move_on_after(0.5):
            await self.asked.wait()
        if self.asked.is_set() and self.report is not None:
            failed = isinstance(self.report, str)
            yield {
                "type": "control_response",
                "response": {
                    "subtype": "error" if failed else "success",
                    "request_id": self.usage_request["request_id"],
                    **({"error": self.report} if failed else {"response": self.report}),
                },
            }
        async for frame in inner:
            yield frame


def reporting(report: Any, frames: Frames | None = None, **kwargs: Any):
    transport = Reporting(frames or reply(text("Hi")) + [result()], report)

    async def go():
        return await single_inference(
            CONVERSATION, tools=[BASH], transport=transport, start_timeout=5, **kwargs
        )

    return anyio.run(go), transport


USAGE = {
    "rate_limits_available": True,
    "subscription_type": "max",
    "rate_limits": {
        "five_hour": {"utilization": 45, "resets_at": "2026-12-19T18:00:00Z"},
        "extra_usage": {"is_enabled": False},
    },
}


def test_the_plans_usage_is_asked_beside_the_request_and_returned_as_sent():
    out, transport = reporting(USAGE, plan_usage=True)
    assert out.plan_usage == USAGE and out.content == [text("Hi")]
    assert transport.usage_request["request"] == {
        "subtype": "get_usage",
        "skip_behaviors": True,
    }


def test_nobody_is_asked_for_the_plans_usage_unless_the_host_wants_it():
    out, transport = reporting(USAGE)
    assert out.plan_usage is None and not transport.asked.is_set()
    assert [m["request"]["subtype"] for m in transport.written if "request" in m] == [
        "initialize"
    ]


@pytest.mark.parametrize("answer", ["Unknown control request", None, {}])
def test_a_claude_code_that_does_not_answer_the_usage_request_changes_nothing(answer):
    # Refused, never answered, or answered with nothing: the request is
    # experimental in the runtime, and the reply does not depend on it.
    out, transport = reporting(answer, plan_usage=True)
    assert transport.asked.is_set() and out.plan_usage is None
    assert (out.content, out.stop_reason) == ([text("Hi")], "end_turn")


def test_a_failed_call_still_says_what_claude_code_knew_of_the_plan():
    failed = result("error_during_execution", api_error_status=429, errors=["limit"])
    with pytest.raises(SingleInferenceError) as caught:
        reporting(USAGE, [failed], plan_usage=True)
    assert caught.value.status == 429 and caught.value.plan_usage == USAGE
    with pytest.raises(SingleInferenceError) as caught:
        reporting(USAGE, [failed])
    assert caught.value.plan_usage is None


# --- a record of the session file, for a process that is killed ---------------


class Recorded(Disk):
    """A call that keeps a record; what the record says while the call runs."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch, *writes: Any):
        super().__init__(root, monkeypatch, *writes)
        self.records = root / "records"
        self.record: dict[str, Any] = {}
        self.written = b""
        self.held = False
        self.fails = False

    def frames(self, request: dict[str, Any]) -> Frames:
        frames = super().frames(request)
        [item] = self.records.glob("*.json")
        self.record = json.loads(item.read_text())
        self.written = self.during[0].read_bytes()
        with item.open("r+") as second:
            self.held = not session_records._lock(second)
        if self.fails:
            return [result("error_during_execution", errors=["no"])]
        return frames

    def run(self, messages=CONVERSATION, **kwargs: Any):
        return super().run(messages, session_records=self.records, **kwargs)


def orphan(root: Path, *, made_folder: bool = True, tail: bytes = b"") -> Path:
    """A session file as a killed call leaves it, with its record."""
    folder = root / "config" / "projects" / "-work"
    folder.mkdir(parents=True, exist_ok=True)
    name = "4d9f2a52-58a3-4f2e-9a8e-0d9d7d1c2b11"
    file = folder / f"{name}.jsonl"
    content = b'{"type":"user","message":{"role":"user","content":"Go."}}\n'
    session_records.SessionRecord(
        root / "records", file, made_folder, content
    )._file.close()  # the process is gone: nothing holds the record
    file.write_bytes(content + tail)
    return file


def test_a_record_is_kept_while_the_session_file_exists(tmp_path, monkeypatch):
    disk = Recorded(tmp_path, monkeypatch)
    disk.run()
    [file] = disk.during
    assert disk.record["session"] == str(file) and disk.held
    assert disk.record["made_folder"] is True
    # What was written, to the byte: that is how the file is known again later.
    assert disk.record["size"] == len(disk.written)
    assert disk.record["sha256"] == hashlib.sha256(disk.written).hexdigest()
    assert list(disk.records.iterdir()) == [] and not file.exists()


def test_the_record_goes_with_the_file_when_the_call_fails(tmp_path, monkeypatch):
    disk = Recorded(tmp_path, monkeypatch)
    disk.fails = True
    with pytest.raises(SingleInferenceError):
        disk.run()
    assert disk.record and list(disk.records.iterdir()) == []
    assert not list(disk.projects.rglob("*.jsonl"))


def test_records_need_a_session_on_disk():
    with pytest.raises(ValueError, match="session_on_disk"):
        run(reply(text("Hi")) + [result()], session_records="records")


def test_an_orphaned_session_is_removed_with_the_folder_made_for_it(tmp_path):
    file = orphan(tmp_path)
    [done] = remove_orphaned_sessions(tmp_path / "records")
    assert done["removed"] and done["session"] == str(file)
    assert not file.exists() and not file.parent.exists()
    assert list((tmp_path / "records").iterdir()) == []


def test_the_persons_own_sessions_beside_an_orphan_are_left_alone(tmp_path):
    file = orphan(tmp_path, made_folder=False)
    theirs = file.with_name("0b0c7d3e-1111-4222-8333-444455556666.jsonl")
    theirs.write_text('{"type":"user"}\n')
    [done] = remove_orphaned_sessions(tmp_path / "records")
    assert done["removed"] and not file.exists()
    assert theirs.read_text() == '{"type":"user"}\n'


def test_a_folder_the_call_made_is_kept_when_something_else_is_in_it(tmp_path):
    file = orphan(tmp_path)
    (file.parent / "memory").mkdir()
    [done] = remove_orphaned_sessions(tmp_path / "records")
    assert done["removed"] and (file.parent / "memory").is_dir()


def test_a_session_whose_call_is_still_running_is_not_touched(tmp_path):
    folder = tmp_path / "config" / "projects" / "-work"
    folder.mkdir(parents=True)
    file = folder / "4d9f2a52-58a3-4f2e-9a8e-0d9d7d1c2b11.jsonl"
    file.write_bytes(b"{}\n")
    record = session_records.SessionRecord(tmp_path / "records", file, True, b"{}\n")
    assert remove_orphaned_sessions(tmp_path / "records") == []
    assert file.exists() and record.path.exists()
    record.close()
    assert not record.path.exists()


BOOKKEEPING = (
    b'{"type":"queue-operation"}\n{"type":"attachment","attachment":{}}\n'
    b'{"type":"assistant","message":{}}\n{"type":"cost-state"}\n'
)


@pytest.mark.parametrize(
    "tail",
    [BOOKKEEPING, BOOKKEEPING + b'{"type":"assis', b"\n\n"],
    ids=["rows of the runtime", "half a row at the end", "blank lines"],
)
def test_what_claude_code_wrote_during_the_call_does_not_save_an_orphan(tmp_path, tail):
    file = orphan(tmp_path, tail=tail)
    [done] = remove_orphaned_sessions(tmp_path / "records")
    assert done["removed"] and not file.exists()


@pytest.mark.parametrize(
    "tail",
    [
        BOOKKEEPING + b'{"type":"user","message":{"content":"carry on"}}\n',
        b'{"type":"user"}',
        b"not a row\n" + BOOKKEEPING,
        b"[1, 2]\n",
    ],
    ids=["a turn was added", "a turn, unfinished", "unreadable", "not a row"],
)
def test_a_session_someone_continued_is_theirs_and_is_kept(tmp_path, tail):
    file = orphan(tmp_path, tail=tail)
    before = file.read_bytes()
    [done] = remove_orphaned_sessions(tmp_path / "records")
    assert not done["removed"] and file.read_bytes() == before
    # It is not looked at again.
    assert remove_orphaned_sessions(tmp_path / "records") == []


def test_a_file_that_is_not_the_one_written_is_kept(tmp_path):
    file = orphan(tmp_path)
    file.write_bytes(b'{"type":"user","message":{"content":"mine"}}\n')
    [done] = remove_orphaned_sessions(tmp_path / "records")
    assert not done["removed"] and "begin" in done["why"] and file.exists()
    file = orphan(tmp_path)
    file.write_bytes(b"{")
    [done] = remove_orphaned_sessions(tmp_path / "records")
    assert not done["removed"] and file.read_bytes() == b"{"


def test_a_record_of_a_file_that_is_gone_is_dropped(tmp_path):
    file = orphan(tmp_path)
    file.unlink()
    [done] = remove_orphaned_sessions(tmp_path / "records")
    assert not done["removed"] and "gone" in done["why"]
    assert not file.parent.exists()
    assert list((tmp_path / "records").iterdir()) == []


@pytest.mark.parametrize(
    "change",
    [
        lambda record, root: record.update(session=str(root / "elsewhere.jsonl")),
        lambda record, root: record.update(session="relative/projects/x/y.jsonl"),
        lambda record, root: record.update(
            session=str(root / "notes" / "4d9f2a52-58a3-4f2e-9a8e-0d9d7d1c2b11.jsonl")
        ),
        lambda record, root: record.update(size="many"),
        lambda record, root: record.update(version=99),
        lambda record, root: record.clear(),
    ],
    ids=[
        "another name",
        "relative",
        "not a projects folder",
        "no size",
        "version",
        "empty",
    ],
)
def test_a_record_that_does_not_describe_a_session_file_removes_nothing(
    tmp_path, change
):
    file = orphan(tmp_path)
    other = tmp_path / "elsewhere.jsonl"
    other.write_text("keep")
    (tmp_path / "notes").mkdir()
    stray = tmp_path / "notes" / file.name
    stray.write_bytes(file.read_bytes())
    [item] = (tmp_path / "records").glob("*.json")
    record = json.loads(item.read_text())
    change(record, tmp_path)
    item.write_text(json.dumps(record) if record else "")
    [done] = remove_orphaned_sessions(tmp_path / "records")
    assert not done["removed"]
    assert file.exists() and other.read_text() == "keep" and stray.exists()
    assert not item.exists()


def test_no_records_is_nothing_to_do(tmp_path):
    assert remove_orphaned_sessions(tmp_path / "never-made") == []


IDLE = "import time; print('ready', flush=True); time.sleep(120)"
DEAF = "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); " + IDLE


@pytest.fixture
def left_running(tmp_path):
    """An orphaned session whose record names a process the call left running."""
    started: list[subprocess.Popen[str]] = []

    def start(code: str = IDLE, **noted: Any) -> tuple[Path, subprocess.Popen[str]]:
        file = orphan(tmp_path)
        process = subprocess.Popen(
            [sys.executable, "-c", code], stdout=subprocess.PIPE, text=True
        )
        started.append(process)
        assert process.stdout is not None and process.stdout.readline() == "ready\n"
        [item] = (tmp_path / "records").glob("*.json")
        note = {
            "pid": process.pid,
            "started": session_records.process_started(process.pid),
            **noted,
        }
        item.with_suffix(".runtime").write_text(json.dumps(note))
        return file, process

    yield start
    for process in started:
        process.kill()
        process.wait(10)


@posix
def test_a_claude_code_its_call_left_running_is_stopped_before_the_file_goes(
    tmp_path, left_running
):
    file, process = left_running()
    [done] = remove_orphaned_sessions(tmp_path / "records")
    assert done == {
        "session": str(file),
        "removed": True,
        "why": "its call ended without removing it",
        "stopped": process.pid,
    }
    # Asked, and it left: nothing is there any more to write the file again.
    assert process.wait(10) == -signal.SIGTERM
    assert not file.exists() and list((tmp_path / "records").iterdir()) == []


@posix
def test_one_that_does_not_leave_when_asked_is_killed(tmp_path, left_running):
    file, process = left_running(DEAF)
    [done] = remove_orphaned_sessions(tmp_path / "records", stop_timeout=0.3)
    assert done["removed"] and done["stopped"] == process.pid
    assert process.wait(10) == -signal.SIGKILL and not file.exists()


@posix
@pytest.mark.parametrize(
    "noted",
    [
        {"started": "Thu Jan  1 00:00:00 1970"},
        {"started": None},
        {"pid": "many"},
        {"pid": True},
    ],
    ids=["another start", "no start", "no number", "not a number"],
)
def test_a_process_that_is_not_the_one_noted_is_never_signalled(
    tmp_path, left_running, noted
):
    # Its number was given to another process since, or the note says nothing
    # that names one process: the file goes, and nobody is stopped.
    file, process = left_running(**noted)
    [done] = remove_orphaned_sessions(tmp_path / "records")
    assert done["removed"] and "stopped" not in done and not file.exists()
    assert process.poll() is None
    assert list((tmp_path / "records").iterdir()) == []


@posix
def test_a_claude_code_that_cannot_be_stopped_keeps_its_file_and_record(
    tmp_path, left_running, monkeypatch
):
    file, process = left_running()
    before = sorted(p.name for p in (tmp_path / "records").iterdir())
    monkeypatch.setattr(session_records.os, "kill", lambda pid, number: None)
    [done] = remove_orphaned_sessions(tmp_path / "records", stop_timeout=0.1)
    # It can still write to the file: removing it now would only make a stray.
    assert done == {
        "session": str(file),
        "removed": False,
        "why": "its Claude Code is still running",
    }
    assert file.exists() and process.poll() is None
    assert sorted(p.name for p in (tmp_path / "records").iterdir()) == before
    monkeypatch.undo()
    [done] = remove_orphaned_sessions(tmp_path / "records")
    assert done["removed"] and done["stopped"] == process.pid and not file.exists()


@posix
def test_a_record_that_names_no_session_file_stops_nobody(tmp_path, left_running):
    file, process = left_running()
    [item] = (tmp_path / "records").glob("*.json")
    item.write_text(json.dumps({"version": 99}))
    [done] = remove_orphaned_sessions(tmp_path / "records")
    assert not done["removed"] and file.exists() and process.poll() is None


@posix
def test_a_call_notes_its_claude_code_beside_the_record(tmp_path):
    file = tmp_path / "config" / "projects" / "-work" / f"{uuid.uuid4()}.jsonl"
    record = session_records.SessionRecord(tmp_path / "records", file, True, b"{}\n")
    before = record.path.read_bytes()
    record.runtime(os.getpid())
    note = json.loads(record.path.with_suffix(".runtime").read_text())
    assert note == {
        "pid": os.getpid(),
        "started": session_records.process_started(os.getpid()),
    }
    # A start time, as well as a number: the number alone is used again.
    assert re.fullmatch(r"\w{3} \w{3} +\d+ \d\d:\d\d:\d\d \d{4}", note["started"])
    assert record.path.read_bytes() == before
    record.close()
    assert list((tmp_path / "records").iterdir()) == []


@posix
def test_a_process_that_is_gone_has_no_start_time():
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait(30)
    assert session_records.process_started(process.pid) is None
    assert session_records.process_started(0) is None


def test_the_session_file_has_its_name_only_when_it_is_complete(tmp_path, monkeypatch):
    disk = Recorded(tmp_path, monkeypatch)
    seen: list[tuple[str, int, bool]] = []
    replace = Path.replace

    def named(source: Path, target: Any) -> Path:
        if str(target).endswith(".jsonl"):
            seen.append((source.name, source.stat().st_size, Path(target).exists()))
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", named)
    disk.run()
    [(name, size, there)] = seen
    assert name.endswith(".jsonl.tmp") and size == len(disk.written) and not there
    assert not list(disk.projects.rglob("*"))


def test_a_call_that_ends_while_writing_leaves_nothing(tmp_path, monkeypatch):
    disk = Recorded(tmp_path, monkeypatch)

    def fail(source: Path, target: Any) -> Path:
        raise OSError("no room")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="no room"):
        disk.run()
    monkeypatch.undo()
    assert not list(disk.projects.rglob("*")) and list(disk.records.iterdir()) == []


@pytest.mark.parametrize("made_folder", [True, False])
def test_half_a_session_file_of_a_killed_call_is_removed(tmp_path, made_folder):
    file = orphan(tmp_path, made_folder=made_folder)
    half = file.with_name(file.name + ".tmp")
    file.rename(half)
    half.write_bytes(half.read_bytes()[:20])
    [done] = remove_orphaned_sessions(tmp_path / "records")
    assert done == {
        "session": str(file),
        "removed": True,
        "why": "its call ended while writing it",
    }
    assert not half.exists() and file.parent.exists() is not made_folder
    assert list((tmp_path / "records").iterdir()) == []


def test_a_session_file_that_is_already_there_is_never_replaced_or_removed(
    tmp_path, monkeypatch
):
    disk = Recorded(tmp_path, monkeypatch)
    taken = uuid.UUID("4d9f2a52-58a3-4f2e-9a8e-0d9d7d1c2b11")
    monkeypatch.setattr(module.uuid, "uuid4", lambda: taken)
    folder = disk.projects / project_key_for_directory(str(disk.work))
    folder.mkdir(parents=True)
    theirs = folder / f"{taken}.jsonl"
    theirs.write_text('{"type":"user"}\n')
    with pytest.raises(FileExistsError):
        disk.run()
    assert theirs.read_text() == '{"type":"user"}\n' and folder.is_dir()
    assert list(disk.records.iterdir()) == []
