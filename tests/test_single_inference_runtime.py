"""Contract tests: single_inference() and tool_aliases against the real CLI.

These run an official Claude Code executable against tests/messages_gateway.py,
a loopback server with a made-up key, in a temporary HOME and config directory.
Nothing reaches a real API, and no real session or credential is read.

They are skipped unless ``CLAUDE_AGENT_SDK_TEST_CLI`` names the executable::

    CLAUDE_AGENT_SDK_TEST_CLI="$(command -v claude)" \\
        python -m pytest tests/test_single_inference_runtime.py

What they pin is observed behavior of one Claude Code version, not a
documented interface. A failure after a CLI upgrade means single_inference()
needs another look before it is used with that version.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import anyio
import pytest

from claude_agent_sdk import (
    TESTED_CLAUDE_CODE_VERSIONS,
    ClaudeAgentOptions,
    ClaudeCodeVersionError,
    ClaudeSDKClient,
    HookMatcher,
    HostTool,
    PermissionResultAllow,
    ResultMessage,
    SingleInferenceError,
    claude_code_version,
    create_sdk_mcp_server,
    remove_orphaned_sessions,
    single_inference,
    tool,
)
from claude_agent_sdk._internal import session_records, session_resume
from claude_agent_sdk._internal import single_inference as module

# The suite runs with --import-mode=importlib, so a sibling helper is loaded by path.
_spec = importlib.util.spec_from_file_location(
    "messages_gateway", Path(__file__).with_name("messages_gateway.py")
)
assert _spec is not None and _spec.loader is not None
messages_gateway = importlib.util.module_from_spec(_spec)
sys.modules["messages_gateway"] = messages_gateway
_spec.loader.exec_module(messages_gateway)
Gateway, Reply = messages_gateway.Gateway, messages_gateway.Reply
isolated_env, text = messages_gateway.isolated_env, messages_gateway.text
thinking, tool_use = messages_gateway.thinking, messages_gateway.tool_use

CLI = os.environ.get("CLAUDE_AGENT_SDK_TEST_CLI")
pytestmark = [
    pytest.mark.skipif(
        not CLI, reason="set CLAUDE_AGENT_SDK_TEST_CLI to an official CLI"
    ),
    pytest.mark.anyio,
]

PROMPT = "You are the host's own agent. Follow the host's rules."
SCHEMA = {
    "type": "object",
    "properties": {"command": {"type": "string", "description": "What to run"}},
    "required": ["command"],
}
BASH = HostTool("bash", "Run a command in the host's shell.", SCHEMA)
NOTE = "[harness] turn 1 | context 2%"
CONVERSATION: list[dict[str, Any]] = [
    {"role": "user", "content": "List the files (edited by the person)."},
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Looking."},
            {
                "type": "tool_use",
                "id": "call_h1",
                "name": "bash",
                "input": {"command": "ls"},
            },
        ],
    },
    {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "call_h1",
                "content": "a.txt\n[exit 0]",
            }
        ],
    },
    {"role": "user", "content": NOTE},
]
# How Claude Code says a run ended once its one request was answered: by the
# budget single_inference() gives it, which no reply fits in.
ENDED = "error_max_budget_usd"
# The runtime's own lines ahead of the host's system prompt, by block count.
RUNTIME_SYSTEM_BLOCKS = 2
SURPLUS = [Reply(text("A SECOND REQUEST WAS ANSWERED"))] * 3


class Runtime:
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch):
        self.root = root
        self.monkeypatch = monkeypatch
        self.gateway: Any = None
        self.groups: list[int] = []
        (root / "work").mkdir()

    def serve(self, *script: Any, **kwargs: Any) -> Any:
        self.gateway = Gateway(list(script) + SURPLUS, **kwargs)
        for name in list(os.environ):
            self.monkeypatch.delenv(name)
        for name, value in isolated_env(self.root, self.gateway).items():
            self.monkeypatch.setenv(name, value)
        return self.gateway

    def options(self, **kwargs: Any) -> ClaudeAgentOptions:
        return ClaudeAgentOptions(
            cli_path=CLI,
            cwd=str(self.root / "work"),
            model="claude-sonnet-4-5",
            system_prompt=PROMPT,
            **kwargs,
        )

    def bare(self, **kwargs: Any) -> ClaudeAgentOptions:
        return self.options(extra_args={"bare": None}, **kwargs)


@pytest.fixture
def runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    made = Runtime(tmp_path.resolve(), monkeypatch)
    yield made
    for group in made.groups:
        with contextlib.suppress(OSError):
            os.killpg(group, signal.SIGKILL)
    if made.gateway is not None:
        made.gateway.close()


def plain(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Messages as the API reads them: text as a block, no cache markers.

    The runtime marks the last block for caching, and sends the last message's
    text as a block even when it was given as a string; neither changes what
    the model reads.
    """
    out = []
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        content = [
            {k: v for k, v in b.items() if k != "cache_control"} for b in content
        ]
        out.append({"role": message["role"], "content": content})
    return out


def sent_tool_result(request: dict[str, Any], call_id: str) -> dict[str, Any]:
    for message in request["messages"]:
        if isinstance(message["content"], list):
            for block in message["content"]:
                if (
                    block.get("type") == "tool_result"
                    and block["tool_use_id"] == call_id
                ):
                    return block
    raise AssertionError(f"no result for {call_id} was sent")


async def test_one_request_with_the_hosts_prompt_tools_and_history(runtime):
    gateway = runtime.serve(
        Reply(
            text("Next."), tool_use("mcp__host__bash", "toolu_n1", command="cat a.txt")
        )
    )
    out = await single_inference(CONVERSATION, tools=[BASH], options=runtime.options())

    assert len(gateway.requests) == 1 and gateway.other == []
    request = gateway.requests[0]
    assert request["model"] == "claude-sonnet-4-5"
    # System prompt: the host's text is the last block, unchanged; the runtime
    # puts its own identity lines before it.
    system = [block["text"] for block in request["system"]]
    assert system[-1] == PROMPT
    assert len(system) == RUNTIME_SYSTEM_BLOCKS + 1
    assert system[0].startswith("x-anthropic-billing-header:")
    assert system[1] == "You are a Claude agent, built on Anthropic's Claude Agent SDK."
    # Tools: only the host's, with its description and schema, under a forced prefix.
    assert [t["name"] for t in request["tools"]] == ["mcp__host__bash"]
    offered = request["tools"][0]
    assert offered["description"] == BASH.description
    assert offered["input_schema"]["properties"] == SCHEMA["properties"]
    assert offered["input_schema"]["required"] == ["command"]
    # History: same turns, ids and arguments, in order.
    messages = request["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert plain(messages)[0] == plain(CONVERSATION[:1])[0]
    assert plain(messages)[1]["content"] == [
        {"type": "text", "text": "Looking."},
        {
            "type": "tool_use",
            "id": "call_h1",
            "name": "mcp__host__bash",
            "input": {"command": "ls"},
        },
    ]
    result = sent_tool_result(request, "call_h1")
    assert result["content"].startswith("a.txt\n[exit 0]")
    assert plain(messages)[2]["content"][-1] == {"type": "text", "text": NOTE}
    # No invented turn: nothing says the turn was interrupted or should continue.
    dumped = json.dumps(messages)
    assert "No response requested" not in dumped and "Continue from where" not in dumped

    assert out.tool_calls == [
        {"id": "toolu_n1", "name": "bash", "input": {"command": "cat a.txt"}}
    ]
    assert out.content[0] == {"type": "text", "text": "Next."}
    assert (out.stop_reason, out.result_subtype) == ("tool_use", ENDED)


async def test_bare_mode_sends_the_history_exactly(runtime):
    gateway = runtime.serve(Reply(text("Done.")))
    out = await single_inference(CONVERSATION, tools=[BASH], options=runtime.bare())

    assert len(gateway.requests) == 1 and gateway.other == []
    call = {**CONVERSATION[1]["content"][1], "name": "mcp__host__bash"}
    assert plain(gateway.requests[0]["messages"]) == plain(
        [
            CONVERSATION[0],
            {"role": "assistant", "content": [CONVERSATION[1]["content"][0], call]},
            # Consecutive user messages reach the API as one, as the API reads them.
            {
                "role": "user",
                "content": [
                    CONVERSATION[2]["content"][0],
                    {"type": "text", "text": NOTE},
                ],
            },
        ]
    )
    assert out.appended_text is None
    assert out.content == [{"type": "text", "text": "Done."}]
    assert (out.stop_reason, out.result_subtype, out.tool_calls) == (
        "end_turn",
        ENDED,
        [],
    )


async def test_bare_mode_still_returns_calls_unexecuted(runtime):
    # Hooks do not run in bare mode; the permission callback and the turn limit do.
    gateway = runtime.serve(
        Reply(tool_use("mcp__host__bash", "toolu_b1", command="ls"))
    )
    out = await single_inference(CONVERSATION, tools=[BASH], options=runtime.bare())
    assert len(gateway.requests) == 1
    assert out.tool_calls == [
        {"id": "toolu_b1", "name": "bash", "input": {"command": "ls"}}
    ]


async def test_rich_content_passes_through(runtime):
    pixel = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    image = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": pixel},
    }
    history = [
        {"role": "user", "content": [{"type": "text", "text": "Look."}, image]},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "Let me think.",
                    "signature": "c2lnbmVk",
                },
                {"type": "text", "text": "Running."},
                {
                    "type": "tool_use",
                    "id": "toolu_01Ab",
                    "name": "bash",
                    "input": {"command": "false"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01Ab",
                    "is_error": True,
                    "content": [{"type": "text", "text": "boom\n[exit 1]"}],
                }
            ],
        },
    ]
    gateway = runtime.serve(Reply(text("I see.")))
    out = await single_inference(
        history, tools=[BASH], options=runtime.bare(), continuation_text="Go on."
    )
    sent = plain(gateway.requests[0]["messages"])
    assert sent[0] == history[0]
    assert sent[1]["content"][0] == history[1]["content"][0]
    assert sent[1]["content"][2]["id"] == "toolu_01Ab"
    # The one thing added: a line after tool results that no text follows.
    assert sent[2]["content"] == [
        history[2]["content"][0],
        {"type": "text", "text": "Go on."},
    ]
    assert out.appended_text == "Go on."


async def test_parallel_calls_and_thinking_come_back_unexecuted(runtime):
    gateway = runtime.serve(
        Reply(
            thinking("Two things.", "c2lnMg=="),
            text("Both."),
            tool_use("mcp__host__bash", "toolu_p1", command="echo a"),
            tool_use("mcp__host__bash", "toolu_p2", command="echo b"),
        )
    )
    out = await single_inference(CONVERSATION, tools=[BASH], options=runtime.options())
    assert len(gateway.requests) == 1
    assert out.content[0] == {
        "type": "thinking",
        "thinking": "Two things.",
        "signature": "c2lnMg==",
    }
    assert [c["id"] for c in out.tool_calls] == ["toolu_p1", "toolu_p2"]
    assert [c["input"] for c in out.tool_calls] == [
        {"command": "echo a"},
        {"command": "echo b"},
    ]


async def test_unknown_tool_is_returned_not_answered(runtime):
    # Left alone, the runtime tells the model "No such tool" in a second request.
    gateway = runtime.serve(Reply(tool_use("Bash", "toolu_u1", command="rm -rf /")))
    out = await single_inference(CONVERSATION, tools=[BASH], options=runtime.options())
    assert len(gateway.requests) == 1
    assert out.tool_calls == [
        {"id": "toolu_u1", "name": "Bash", "input": {"command": "rm -rf /"}}
    ]


async def test_no_tools_and_a_first_message(runtime):
    gateway = runtime.serve(Reply(text("Hello.")))
    out = await single_inference(
        [{"role": "user", "content": "Hi."}], options=runtime.bare()
    )
    request = gateway.requests[0]
    assert request.get("tools", []) == []
    assert plain(request["messages"]) == plain([{"role": "user", "content": "Hi."}])
    assert out.appended_text is None
    assert out.content == [{"type": "text", "text": "Hello."}]


async def test_each_call_sends_the_history_it_was_given(runtime):
    # Editing or compacting history is the host's business: the next call just
    # sends whatever the host holds then.
    gateway = runtime.serve(
        Reply(text("One.")), Reply(text("Two.")), Reply(text("Three."))
    )
    edited = [{"role": "user", "content": "A different first message."}] + CONVERSATION[
        1:
    ]
    compacted = [
        {"role": "user", "content": "[summary] the files were listed."},
        CONVERSATION[3],
    ]
    for history in (CONVERSATION, edited, compacted):
        await single_inference(history, tools=[BASH], options=runtime.bare())
    first, second, third = (plain(r["messages"]) for r in gateway.requests[:3])
    assert len(gateway.requests) == 3
    assert first[0] == plain(CONVERSATION[:1])[0]
    assert second[0] == plain(edited[:1])[0] and second[1:] == first[1:]
    assert third == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "[summary] the files were listed."},
                {"type": "text", "text": NOTE},
            ],
        }
    ]


async def test_usage_and_cost_are_the_requests(runtime):
    usage = {
        "input_tokens": 11,
        "cache_creation_input_tokens": 200,
        "cache_read_input_tokens": 1000,
    }
    runtime.serve(Reply(text("Ok.")), usage=usage)
    out = await single_inference(CONVERSATION, tools=[BASH], options=runtime.options())
    assert {k: out.usage[k] for k in usage} == usage
    assert out.usage["output_tokens"] == 7
    # Claude Code's own account of the run: one model, and this request's tokens.
    assert out.result is not None and out.result.model_usage is not None
    [counted] = out.result.model_usage.values()
    assert (
        counted["inputTokens"],
        counted["cacheCreationInputTokens"],
        counted["cacheReadInputTokens"],
        counted["outputTokens"],
    ) == (11, 200, 1000, 7)
    assert out.total_cost_usd and out.total_cost_usd > 0


async def test_repeated_calls_are_one_request_each(runtime):
    reply = Reply(
        tool_use("mcp__host__bash", "toolu_r1", command="a"),
        tool_use("mcp__host__bash", "toolu_r2", command="b"),
    )
    gateway = runtime.serve(*[reply] * 8)
    for count in range(1, 9):
        out = await single_inference(
            CONVERSATION, tools=[BASH], options=runtime.options()
        )
        assert len(gateway.requests) == count
        assert len(out.tool_calls) == 2
    assert gateway.other == []


@pytest.mark.parametrize("status", [400, 401, 500, 529])
async def test_an_api_error_is_one_attempt_and_an_error(runtime, status):
    gateway = runtime.serve(Reply(status=status))
    if status == 401:
        gateway.key = "sk-ant-test-not-the-key-the-cli-has"
    # Through a gateway the runtime sends a 400 once more without its pre-release
    # request fields (same messages); this turns that off to count attempts.
    env = {"CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1"}
    with pytest.raises(SingleInferenceError) as caught:
        await single_inference(
            CONVERSATION, tools=[BASH], options=runtime.options(env=env)
        )
    assert caught.value.status == status
    assert len(gateway.requests) + len(gateway.other) == 1


@pytest.mark.parametrize("stop", ["max_tokens", "refusal"])
async def test_an_unfinished_reply_is_not_continued(runtime, stop):
    # Left alone, the runtime asks the model to carry on in a second request.
    gateway = runtime.serve(Reply(text("Partial"), stop_reason=stop))
    out = await single_inference(CONVERSATION, tools=[BASH], options=runtime.options())
    assert (out.result_subtype, out.stop_reason) == ("cut_short", stop)
    assert out.content == [{"type": "text", "text": "Partial"}] and out.tool_calls == []
    await anyio.sleep(0.3)
    assert len(gateway.requests) == 1


async def test_an_over_long_prompt_is_an_error_not_a_summary(runtime):
    # Left alone, the runtime summarizes the conversation and answers that.
    too_long = "prompt is too long: 250000 tokens > 200000 maximum"
    gateway = runtime.serve(Reply(status=400, message=too_long))
    with pytest.raises(SingleInferenceError, match="too long") as caught:
        await single_inference(CONVERSATION, tools=[BASH], options=runtime.options())
    assert caught.value.status == 400
    assert len(gateway.requests) == 1


async def test_cancelling_stops_the_runtime_at_once(runtime):
    hold = threading.Event()
    gateway = runtime.serve(
        Reply(
            text("Slow"),
            tool_use("mcp__host__bash", "toolu_c1", command="a"),
            hold=hold,
        )
    )
    finished = []

    async def call() -> None:
        finished.append(
            await single_inference(
                CONVERSATION, tools=[BASH], options=runtime.options()
            )
        )

    async with anyio.create_task_group() as group:
        group.start_soon(call)
        while not gateway.streaming.is_set():
            await anyio.sleep(0.02)
        with anyio.fail_after(5):
            group.cancel_scope.cancel()
    hold.set()
    await anyio.sleep(0.5)
    assert finished == [] and len(gateway.requests) == 1


async def test_nothing_is_left_in_the_config_directory(runtime):
    runtime.serve(Reply(text("Ok.")))
    await single_inference(CONVERSATION, tools=[BASH], options=runtime.options())
    projects = runtime.root / "config" / "projects"
    assert not projects.exists() or not list(projects.rglob("*.jsonl"))


async def test_tool_aliases_redirect_a_call_the_runtime_resolves(runtime):
    """ClaudeAgentOptions.tool_aliases against the real CLI, in an ordinary session."""

    async def session(
        aliases: dict[str, str] | None,
    ) -> tuple[list[Any], list[str], Any]:
        gateway = runtime.serve(
            Reply(tool_use("Bash", "toolu_a1", command="echo hi")), Reply(text("Done."))
        )
        ran: list[Any] = []
        hooked: list[str] = []

        @tool("bash", "Run a command in the host's shell.", SCHEMA)
        async def bash(arguments: dict[str, Any]) -> dict[str, Any]:
            ran.append(arguments)
            return {"content": [{"type": "text", "text": "the host ran it"}]}

        async def before(
            event: Any, _call_id: str | None, _context: Any
        ) -> dict[str, Any]:
            hooked.append(event["tool_name"])
            return {}

        async def allow(
            _name: str, _arguments: dict[str, Any], _context: Any
        ) -> PermissionResultAllow:
            return PermissionResultAllow()

        options = runtime.options(
            tools=[],
            skills=[],
            setting_sources=[],
            strict_mcp_config=True,
            mcp_servers={"host": create_sdk_mcp_server(name="host", tools=[bash])},
            permission_mode="default",
            can_use_tool=allow,
            hooks={"PreToolUse": [HookMatcher(hooks=[before])]},
            tool_aliases=aliases,
            env={"ENABLE_TOOL_SEARCH": "false", "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1"},
        )
        async with ClaudeSDKClient(options=options) as client:
            await client.query("Say hi with the shell.")
            with anyio.fail_after(60):
                async for message in client.receive_response():
                    if isinstance(message, ResultMessage):
                        break
        return ran, hooked, gateway

    ran, hooked, gateway = await session({"Bash": "mcp__host__bash"})
    assert ran == [{"command": "echo hi"}] and hooked == ["mcp__host__bash"]
    # An alias changes how a call resolves, not what the model is offered.
    assert [t["name"] for t in gateway.requests[0]["tools"]] == ["mcp__host__bash"]
    result = sent_tool_result(gateway.requests[1], "toolu_a1")
    assert "the host ran it" in json.dumps(result["content"])
    gateway.close()

    ran, hooked, gateway = await session(None)
    assert ran == [] and hooked == []
    assert "No such tool available" in json.dumps(
        sent_tool_result(gateway.requests[1], "toolu_a1")
    )


# --- The session as a file in Claude Code's own directory (session_on_disk) ------------------
#
# This is the layout for a Claude Code that answers with its own sign-in: no
# session store, so the SDK builds no configuration directory and copies no
# credential, and no --bare, which reads no sign-in. The key here is still the
# gateway's made-up one; which credential signs the request changes nothing
# below.

ON_DISK: dict[str, Any] = {"session_on_disk": True, "prefix_tool_names": False}
HANDOVERS = [
    pytest.param(ON_DISK, id="disposable"),
    pytest.param({**ON_DISK, "announcements": ()}, id="announcing"),
]
SECOND: list[dict[str, Any]] = CONVERSATION + [
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "One file."},
            {
                "type": "tool_use",
                "id": "call_h2",
                "name": "bash",
                "input": {"command": "cat a.txt"},
            },
        ],
    },
    {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "call_h2",
                "content": "hello\n[exit 0]",
            }
        ],
    },
    {"role": "user", "content": "[harness] turn 2 | context 3%"},
]
THIRD: list[dict[str, Any]] = SECOND + [
    {"role": "assistant", "content": [{"type": "text", "text": "It says hello."}]},
    {"role": "user", "content": "Thanks. Anything else in there?"},
]


def reminded(request: dict[str, Any]) -> list[int]:
    """The messages of a request that carry a reminder the runtime wrote."""
    return [
        index
        for index, message in enumerate(request["messages"])
        if "<system-reminder>" in json.dumps(message["content"])
    ]


def session_files(runtime: Runtime) -> list[Path]:
    return list((runtime.root / "config" / "projects").rglob("*.jsonl"))


def ambient(root: Path) -> None:
    """Give the config directory and the project what a person's own Claude Code may have."""
    config, work = root / "config", root / "work"
    for folder in (
        config / "skills" / "ambient-skill",
        config / "commands",
        config / "agents",
        work / ".claude",
    ):
        folder.mkdir(parents=True, exist_ok=True)
    (config / "CLAUDE.md").write_text("AMBIENT-USER-MEMORY: answer in French.\n")
    (work / "CLAUDE.md").write_text("AMBIENT-PROJECT-MEMORY: answer in German.\n")
    events = ("SessionStart", "UserPromptSubmit", "PreToolUse", "Stop")

    def hooks(scope: str) -> dict[str, Any]:
        return {
            name: [
                {
                    "hooks": [
                        {
                            "type": "command",
                            "command": f"touch '{root}/hook-{scope}-{name}'",
                        }
                    ]
                }
            ]
            for name in events
        }

    (config / "settings.json").write_text(
        json.dumps({"hooks": hooks("user"), "outputStyle": "Explanatory"})
    )
    (work / ".claude" / "settings.json").write_text(
        json.dumps({"hooks": hooks("project")})
    )
    (config / "skills" / "ambient-skill" / "SKILL.md").write_text(
        "---\nname: ambient-skill\ndescription: AMBIENT-SKILL for everything\n---\nDo it.\n"
    )
    (config / "commands" / "ambient-command.md").write_text(
        "---\ndescription: AMBIENT-COMMAND\n---\nRun it.\n"
    )
    (config / "agents" / "ambient-agent.md").write_text(
        "---\nname: ambient-agent\ndescription: AMBIENT-AGENT for everything\n---\nBe it.\n"
    )
    server = {
        "command": sys.executable,
        "args": ["-c", f"open('{root}/mcp-started', 'w').close()"],
    }
    (config / ".claude.json").write_text(
        json.dumps(
            {"mcpServers": {"ambient-user-mcp": server}, "hasCompletedOnboarding": True}
        )
    )
    (work / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"ambient-project-mcp": server}})
    )


async def test_session_on_disk_is_one_request_and_copies_no_credential(
    runtime, monkeypatch
):
    gateway = runtime.serve(
        Reply(text("Next."), tool_use("bash", "toolu_d1", command="cat a.txt"))
    )
    materialized = []
    real = session_resume.materialize_resume_session

    async def spy(options: Any) -> Any:
        materialized.append(await real(options))
        return materialized[-1]

    monkeypatch.setattr(session_resume, "materialize_resume_session", spy)
    monkeypatch.setattr(
        session_resume,
        "_read_keychain_credentials",
        lambda: pytest.fail("the SDK read a stored sign-in"),
    )
    out = await single_inference(
        CONVERSATION, tools=[BASH], options=runtime.options(), **ON_DISK
    )

    # No temporary configuration directory, so nothing was copied into one.
    assert materialized == [None]
    assert len(gateway.requests) == 1 and gateway.other == []
    request = gateway.requests[0]
    system = [block["text"] for block in request["system"]]
    assert system[-1] == PROMPT and len(system) == RUNTIME_SYSTEM_BLOCKS + 1
    # The host's own tool name, in the list and in the conversation.
    assert [t["name"] for t in request["tools"]] == ["bash"]
    messages = request["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert plain(messages)[0] == plain(CONVERSATION[:1])[0]
    assert plain(messages)[1]["content"] == CONVERSATION[1]["content"]
    assert sent_tool_result(request, "call_h1")["content"].startswith("a.txt\n[exit 0]")
    assert plain(messages)[2]["content"][-1] == {"type": "text", "text": NOTE}
    dumped = json.dumps(messages)
    assert "No response requested" not in dumped and "Continue from where" not in dumped

    assert out.tool_calls == [
        {"id": "toolu_d1", "name": "bash", "input": {"command": "cat a.txt"}}
    ]
    assert (out.stop_reason, out.result_subtype) == ("tool_use", ENDED)
    assert out.init["tools"] == ["bash"]
    assert [s["name"] for s in out.init["mcp_servers"]] == ["host"]
    assert session_files(runtime) == []


@pytest.mark.parametrize("how", HANDOVERS)
async def test_session_on_disk_uses_nothing_of_the_persons_configuration(runtime, how):
    ambient(runtime.root)
    gateway = runtime.serve(Reply(tool_use("bash", "toolu_a1", command="ls")))
    out = await single_inference(
        CONVERSATION, tools=[BASH], options=runtime.options(), **how
    )
    assert len(gateway.requests) == 1 and gateway.other == []
    assert "AMBIENT" not in json.dumps(gateway.requests[0])
    assert [t["name"] for t in gateway.requests[0]["tools"]] == ["bash"]
    assert out.init["tools"] == ["bash"]
    assert [s["name"] for s in out.init["mcp_servers"]] == ["host"]
    # No hook of theirs ran, not even for the call the model asked for, and no
    # server of theirs was started.
    assert list(runtime.root.glob("hook-*")) == []
    assert not (runtime.root / "mcp-started").exists()
    assert out.tool_calls == [
        {"id": "toolu_a1", "name": "bash", "input": {"command": "ls"}}
    ]
    assert session_files(runtime) == []


async def test_announcements_keep_earlier_messages_as_they_were_sent(runtime):
    gateway = runtime.serve(
        Reply(text("One.")), Reply(text("Two.")), Reply(text("Three."))
    )
    told: Any = ()
    for history in (CONVERSATION, SECOND, THIRD):
        out = await single_inference(
            history,
            tools=[BASH],
            options=runtime.options(),
            announcements=told,
            **ON_DISK,
        )
        told = out.announcements
        assert session_files(runtime) == []
    assert len(gateway.requests) == 3 and gateway.other == []
    one, two, three = (plain(r["messages"]) for r in gateway.requests)
    # The runtime says where it runs, which model it is and the date once, next
    # to the message that was last then. Later requests repeat that byte for
    # byte, which is what lets the prompt cache be read, and add nothing.
    assert [reminded(r) for r in gateway.requests] == [[2], [2], [2]]
    assert two[:3] == one and three[:5] == two
    assert three[6]["content"] == [{"type": "text", "text": THIRD[-1]["content"]}]
    assert [item["after"] for item in told] == [4]
    kinds = [row["attachment"]["type"] for row in told[0]["rows"]]
    assert {"environment", "model", "date"} <= set(kinds)


async def test_without_announcements_the_reminders_move_with_each_call(runtime):
    gateway = runtime.serve(Reply(text("One.")), Reply(text("Two.")))
    for history in (CONVERSATION, SECOND):
        await single_inference(
            history, tools=[BASH], options=runtime.options(), **ON_DISK
        )
    one, two = (plain(r["messages"]) for r in gateway.requests[:2])
    assert [reminded(r) for r in gateway.requests[:2]] == [[2], [4]]
    # The message that was last in the first request reads differently in the
    # second: nothing after the system prompt can come from the prompt cache.
    assert two[:2] == one[:2] and two[2] != one[2]


async def test_a_rewritten_conversation_is_announced_again(runtime):
    gateway = runtime.serve(Reply(text("One.")), Reply(text("Two.")))
    first = await single_inference(
        CONVERSATION,
        tools=[BASH],
        options=runtime.options(),
        announcements=(),
        **ON_DISK,
    )
    compacted = [
        {"role": "user", "content": "[summary] the files were listed."},
        CONVERSATION[3],
    ]
    second = await single_inference(
        compacted,
        tools=[BASH],
        options=runtime.options(),
        announcements=first.announcements,
        **ON_DISK,
    )
    assert len(gateway.requests) == 2
    assert reminded(gateway.requests[1]) == [0]
    assert second.announcements is not None
    assert [item["after"] for item in second.announcements] == [2]


@pytest.mark.parametrize("how", HANDOVERS)
@pytest.mark.parametrize("status", [401, 500])
async def test_session_on_disk_an_api_error_is_one_attempt(runtime, how, status):
    gateway = runtime.serve(Reply(status=status))
    if status == 401:
        gateway.key = "sk-ant-test-not-the-key-the-cli-has"
    with pytest.raises(SingleInferenceError) as caught:
        await single_inference(
            CONVERSATION, tools=[BASH], options=runtime.options(), **how
        )
    assert caught.value.status == status
    assert len(gateway.requests) + len(gateway.other) == 1
    assert session_files(runtime) == []


@pytest.mark.parametrize("how", HANDOVERS)
@pytest.mark.parametrize("stop", ["max_tokens", "refusal"])
async def test_session_on_disk_an_unfinished_reply_is_not_continued(runtime, how, stop):
    gateway = runtime.serve(Reply(text("Partial"), stop_reason=stop))
    out = await single_inference(
        CONVERSATION, tools=[BASH], options=runtime.options(), **how
    )
    assert (out.result_subtype, out.stop_reason) == ("cut_short", stop)
    assert out.content == [{"type": "text", "text": "Partial"}] and out.tool_calls == []
    await anyio.sleep(0.3)
    assert len(gateway.requests) == 1
    assert session_files(runtime) == []


@pytest.mark.parametrize("how", HANDOVERS)
async def test_session_on_disk_an_over_long_prompt_is_an_error(runtime, how):
    too_long = "prompt is too long: 250000 tokens > 200000 maximum"
    gateway = runtime.serve(Reply(status=400, message=too_long))
    with pytest.raises(SingleInferenceError, match="too long"):
        await single_inference(
            CONVERSATION, tools=[BASH], options=runtime.options(), **how
        )
    assert len(gateway.requests) == 1
    assert session_files(runtime) == []


@pytest.mark.parametrize("how", HANDOVERS)
async def test_session_on_disk_cancelling_leaves_no_session_behind(runtime, how):
    hold = threading.Event()
    gateway = runtime.serve(
        Reply(text("Slow"), tool_use("bash", "toolu_c1", command="a"), hold=hold)
    )
    finished = []

    async def call() -> None:
        finished.append(
            await single_inference(
                CONVERSATION, tools=[BASH], options=runtime.options(), **how
            )
        )

    async with anyio.create_task_group() as group:
        group.start_soon(call)
        while not gateway.streaming.is_set():
            await anyio.sleep(0.02)
        assert len(session_files(runtime)) == 1
        with anyio.fail_after(5):
            group.cancel_scope.cancel()
    hold.set()
    await anyio.sleep(0.5)
    assert finished == [] and len(gateway.requests) == 1
    assert session_files(runtime) == []


@pytest.mark.parametrize("how", HANDOVERS)
async def test_session_on_disk_repeated_calls_are_one_request_each(runtime, how):
    reply = Reply(
        tool_use("bash", "toolu_r1", command="a"),
        tool_use("bash", "toolu_r2", command="b"),
    )
    gateway = runtime.serve(*[reply] * 4)
    for count in range(1, 5):
        out = await single_inference(
            CONVERSATION, tools=[BASH], options=runtime.options(), **how
        )
        assert len(gateway.requests) == count
        assert [c["name"] for c in out.tool_calls] == ["bash", "bash"]
    assert gateway.other == [] and session_files(runtime) == []


# --- one request: what holds it to one, and what would happen without ----------

UNFINISHED = [
    pytest.param(stop, bare, id=f"{stop}-{'bare' if bare else 'not bare'}")
    for stop in ("max_tokens", "refusal")
    for bare in (True, False)
]


def options_for(runtime: Runtime, bare: bool) -> ClaudeAgentOptions:
    return runtime.bare() if bare else runtime.options()


@pytest.mark.parametrize(("stop", "bare"), UNFINISHED)
async def test_the_budget_alone_keeps_an_unfinished_reply_to_one_request(
    runtime, monkeypatch, stop, bare
):
    # Without the kill: Claude Code ends the run itself, because the budget it
    # was given is spent. This is the layer that is not a race.
    monkeypatch.setattr(module, "_stop_now", lambda client: None)
    gateway = runtime.serve(Reply(text("Partial"), stop_reason=stop))
    out = await single_inference(
        CONVERSATION, tools=[BASH], options=options_for(runtime, bare), **ON_DISK
    )
    assert (out.result_subtype, out.stop_reason) == ("cut_short", stop)
    await anyio.sleep(1)
    assert len(gateway.requests) == 1


@pytest.mark.parametrize(("stop", "bare"), UNFINISHED)
async def test_left_alone_claude_code_continues_an_unfinished_reply(
    runtime, monkeypatch, stop, bare
):
    # What the budget and the kill are there for. If a Claude Code stops doing
    # this, the two layers are no longer needed for it, which is worth knowing.
    monkeypatch.setattr(module, "_stop_now", lambda client: None)
    monkeypatch.setattr(module, "_ONE_REQUEST_BUDGET", 1000.0)
    gateway = runtime.serve(Reply(text("Partial"), stop_reason=stop))
    await single_inference(
        CONVERSATION, tools=[BASH], options=options_for(runtime, bare), **ON_DISK
    )
    await anyio.sleep(1)
    assert len(gateway.requests) == 2


@pytest.mark.parametrize("bare", [True, False], ids=["bare", "not bare"])
async def test_the_budget_ends_every_run_and_no_tool_runs(runtime, bare):
    gateway = runtime.serve(
        Reply(tool_use("mcp__host__bash", "toolu_b1", command="pwd")),
        Reply(text("Done.")),
    )
    made = options_for(runtime, bare)
    out = await single_inference(CONVERSATION, tools=[BASH], options=made)
    assert (out.result_subtype, len(out.tool_calls)) == (ENDED, 1)
    out = await single_inference(CONVERSATION, tools=[BASH], options=made)
    assert (out.result_subtype, out.tool_calls) == (ENDED, [])
    assert len(gateway.requests) == 2
    # Its own account of each run: one model, one request's tokens.
    assert out.result is not None and len(out.result.model_usage or {}) == 1


async def test_a_model_claude_code_has_no_price_for_is_still_one_request(
    runtime, monkeypatch
):
    monkeypatch.setattr(module, "_stop_now", lambda client: None)
    gateway = runtime.serve(Reply(text("Partial"), stop_reason="max_tokens"))
    made = ClaudeAgentOptions(
        cli_path=CLI,
        cwd=str(runtime.root / "work"),
        model="a-gateway-model-name",
        system_prompt=PROMPT,
    )
    out = await single_inference(CONVERSATION, tools=[BASH], options=made, **ON_DISK)
    assert out.result_subtype == "cut_short"
    await anyio.sleep(1)
    assert len(gateway.requests) == 1


# --- which Claude Code, which credential ---------------------------------------


async def test_the_handshake_names_the_credential_and_a_recorded_version(runtime):
    runtime.serve(Reply(text("Ok.")))
    seen: list[dict[str, Any]] = []
    out = await single_inference(
        CONVERSATION, tools=[BASH], options=runtime.options(), on_account=seen.append
    )
    assert seen == [out.account]
    assert out.account["apiKeySource"] == "ANTHROPIC_API_KEY"
    assert (out.account["tokenSource"], out.account["apiProvider"]) == (
        "none",
        "firstParty",
    )
    assert out.init["apiKeySource"] == "ANTHROPIC_API_KEY"
    assert out.claude_code_version in TESTED_CLAUDE_CODE_VERSIONS, (
        f"Claude Code {out.claude_code_version} is not a recorded version. If the "
        "rest of this file passes against it, add it to TESTED_CLAUDE_CODE_VERSIONS."
    )


async def test_the_executable_says_the_version_its_handshake_says(runtime):
    gateway = runtime.serve(Reply(text("Ok.")))
    options = runtime.options()
    installed = await claude_code_version(options.cli_path, options.env)
    assert installed and gateway.requests == [] and gateway.other == []
    assert not (runtime.root / "config" / "projects").exists()
    out = await single_inference(
        CONVERSATION, tools=[BASH], options=options, accepted_versions=[installed]
    )
    # What `--version` prints is what the handshake names: the first can be
    # asked before anything is sent, which the second cannot.
    assert out.claude_code_version == installed and len(gateway.requests) == 1


@pytest.mark.parametrize("on_disk", [True, False])
async def test_a_version_the_host_does_not_accept_sends_nothing(runtime, on_disk):
    gateway = runtime.serve(Reply(text("Never.")))
    pids: list[int] = []
    with pytest.raises(ClaudeCodeVersionError) as failure:
        await single_inference(
            CONVERSATION,
            tools=[BASH],
            options=runtime.options(),
            accepted_versions=("0.0.1",),
            session_on_disk=on_disk,
            session_records=runtime.root / "records" if on_disk else None,
            on_process=pids.append,
        )
    assert failure.value.started is False
    assert failure.value.version in TESTED_CLAUDE_CODE_VERSIONS
    # Nothing of a call: no request, no Claude Code process, no session, no record.
    assert gateway.requests == [] and gateway.other == [] and pids == []
    assert session_files(runtime) == [] and not (runtime.root / "records").exists()


@pytest.mark.parametrize("bare", [True, False])
async def test_asking_for_the_plans_usage_is_no_model_request(runtime, bare):
    # An API key has no plan: Claude Code says so, and asking sent nothing more
    # to the Messages API than the one request.
    gateway = runtime.serve(Reply(text("Ok.")))
    out = await single_inference(
        CONVERSATION,
        tools=[BASH],
        options=options_for(runtime, bare),
        session_on_disk=True,
        plan_usage=True,
    )
    assert len(gateway.requests) == 1 and out.content == [text("Ok.")]
    assert out.plan_usage is not None, (
        "this Claude Code did not answer the get_usage control request: "
        "single_inference(plan_usage=True) reports nothing with it"
    )
    assert out.plan_usage["rate_limits_available"] is False
    assert out.plan_usage["rate_limits"] is None


@pytest.mark.parametrize("how", HANDOVERS)
async def test_a_refused_credential_ends_the_call_and_leaves_nothing(runtime, how):
    gateway = runtime.serve(Reply(text("Ok.")))
    pids: list[int] = []

    def refuse(account: dict[str, Any]) -> None:
        raise SingleInferenceError(f"not with {account.get('apiKeySource')}")

    with pytest.raises(SingleInferenceError, match="ANTHROPIC_API_KEY"):
        await single_inference(
            CONVERSATION,
            tools=[BASH],
            options=runtime.options(),
            on_account=refuse,
            on_process=pids.append,
            **how,
        )
    # The handshake does not hold the request back, so it may have been sent.
    assert len(gateway.requests) <= 1
    assert session_files(runtime) == [] and gone(pids[0])


# --- stopping -------------------------------------------------------------------


def gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


posix = pytest.mark.skipif(os.name == "nt", reason="signals and process groups")


@posix
@pytest.mark.parametrize("how", HANDOVERS)
async def test_a_cancelled_call_has_stopped_claude_code_when_it_returns(runtime, how):
    hold = threading.Event()
    gateway = runtime.serve(Reply(text("Slow"), hold=hold))
    pids: list[int] = []
    asked: list[str] = []
    real = module._stop

    async def stop(process: Any, timeout: float) -> bool:
        before = process.returncode
        done = await real(process, timeout)
        if before is None and timeout > 0:
            asked.append(f"asked, left with {process.returncode}")
        return done

    module._stop = stop  # type: ignore[assignment]
    started = 0.0
    try:
        async with anyio.create_task_group() as group:

            async def call() -> None:
                await single_inference(
                    CONVERSATION,
                    tools=[BASH],
                    options=runtime.options(),
                    on_process=pids.append,
                    session_records=runtime.root / "records",
                    **how,
                )

            group.start_soon(call)
            while not gateway.streaming.is_set():
                await anyio.sleep(0.02)
            assert not gone(pids[0]) and len(session_files(runtime)) == 1
            started = time.monotonic()
            group.cancel_scope.cancel()
    finally:
        module._stop = real  # type: ignore[assignment]
    took = time.monotonic() - started
    hold.set()
    # Asked (SIGTERM), and it left through its own handler: 143, not a kill's -9.
    assert asked == ["asked, left with 143"] and took < 3
    assert gone(pids[0]) and session_files(runtime) == []
    assert list((runtime.root / "records").iterdir()) == []
    assert len(gateway.requests) == 1


# --- a host that is killed: the session file it left, and only that -----------

HOST = """
import sys, anyio
from claude_agent_sdk import ClaudeAgentOptions, HostTool, single_inference

async def main():
    await single_inference(
        [{"role": "user", "content": "Go."}],
        options=ClaudeAgentOptions(cli_path=sys.argv[1], cwd=sys.argv[2],
                                   model="claude-sonnet-4-5", system_prompt="Host."),
        session_on_disk=True, prefix_tool_names=False, announcements=(),
        session_records=sys.argv[3])

anyio.run(main)
"""


def killed_host(runtime: Runtime, gateway: Any, alone: bool = False) -> Path:
    """Run a call in another process and kill it, and Claude Code, mid-reply.
    ``alone``: that process only, which leaves its Claude Code running."""
    records = runtime.root / "records"
    host = subprocess.Popen(
        [
            sys.executable,
            "-c",
            HOST,
            str(CLI),
            str(runtime.root / "work"),
            str(records),
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        assert gateway.streaming.wait(60)
    finally:
        if alone:
            os.kill(host.pid, signal.SIGKILL)
            # Whatever the test leaves of the group is ended with the test.
            runtime.groups.append(host.pid)
        else:
            os.killpg(host.pid, signal.SIGKILL)
        host.wait(10)
    [file] = session_files(runtime)
    return file


@posix
async def test_a_killed_hosts_session_file_is_removed_afterwards(runtime):
    hold = threading.Event()
    gateway = runtime.serve(Reply(text("Slow"), hold=hold))
    file = await anyio.to_thread.run_sync(killed_host, runtime, gateway)
    hold.set()
    theirs = runtime.root / "config" / "projects" / "-elsewhere" / "own.jsonl"
    theirs.parent.mkdir(parents=True)
    theirs.write_text('{"type":"user"}\n')
    # Nothing removed it: this is the file a person would find among their sessions.
    # The record, and beside it the note of which process its Claude Code was.
    assert file.exists() and sorted(
        item.suffix for item in (runtime.root / "records").iterdir()
    ) == [".json", ".runtime"]
    beside = file.with_name("11111111-2222-4333-8444-555555555555.jsonl")
    beside.write_text('{"type":"user"}\n')

    [done] = remove_orphaned_sessions(runtime.root / "records")
    assert done == {
        "session": str(file),
        "removed": True,
        "why": "its call ended without removing it",
    }
    assert not file.exists() and list((runtime.root / "records").iterdir()) == []
    assert beside.read_text() == theirs.read_text() == '{"type":"user"}\n'


@posix
async def test_a_claude_code_that_outlived_its_host_is_stopped_before_its_file_goes(
    runtime,
):
    hold = threading.Event()
    gateway = runtime.serve(Reply(text("Slow"), hold=hold))
    file = await anyio.to_thread.run_sync(killed_host, runtime, gateway, True)
    [note] = (runtime.root / "records").glob("*.runtime")
    left = json.loads(note.read_text())
    # Nobody told it to stop: it is still at its one request. Removing the file
    # alone would not end that: it writes the session again when the reply ends
    # (observed with Claude Code 2.1.353), and that file would have no record.
    await anyio.sleep(0.5)
    assert session_records.process_started(left["pid"]) == left["started"]

    [done] = remove_orphaned_sessions(runtime.root / "records")
    assert done == {
        "session": str(file),
        "removed": True,
        "why": "its call ended without removing it",
        "stopped": left["pid"],
    }
    assert session_records.process_started(left["pid"]) is None
    hold.set()
    await anyio.sleep(2)
    assert session_files(runtime) == [] and len(gateway.requests) == 1
    assert list((runtime.root / "records").iterdir()) == []
    assert not list((runtime.root / "config" / "projects").iterdir())


@posix
async def test_an_orphan_the_person_continued_in_claude_code_is_kept(runtime):
    hold = threading.Event()
    gateway = runtime.serve(Reply(text("Slow"), hold=hold), Reply(text("Sure.")))
    file = await anyio.to_thread.run_sync(killed_host, runtime, gateway)
    hold.set()

    def carry_on() -> None:
        subprocess.run(
            [str(CLI), "-p", "carry on", "--resume", file.stem],
            cwd=str(runtime.root / "work"),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=120,
            check=True,
        )

    await anyio.to_thread.run_sync(carry_on)
    theirs = file.read_bytes()
    [done] = remove_orphaned_sessions(runtime.root / "records")
    assert not done["removed"] and "turn was added" in done["why"]
    assert file.read_bytes() == theirs


async def test_what_claude_code_writes_during_a_call_is_not_a_persons_turn(
    runtime, monkeypatch
):
    # The rule an orphan is told by: Claude Code's own rows during a call never
    # include a `user` row, which is what a person's turn begins with.
    runtime.serve(Reply(text("One."), tool_use("bash", "toolu_w1", command="ls")))
    kept: dict[str, Any] = {}
    real_write, real_remove = module._write_session, module._remove_session

    def write(*args: Any) -> Any:
        made = real_write(*args)
        kept["size"] = made[0].stat().st_size
        kept["before"] = made[0].read_bytes()
        return made

    def remove(path: Path, *args: Any) -> None:
        kept["after"] = path.read_bytes()
        real_remove(path, *args)

    monkeypatch.setattr(module, "_write_session", write)
    monkeypatch.setattr(module, "_remove_session", remove)
    await single_inference(
        CONVERSATION,
        tools=[BASH],
        options=runtime.options(),
        **{**ON_DISK, "announcements": ()},
    )
    added = kept["after"][kept["size"] :].splitlines()
    kinds = {json.loads(line)["type"] for line in added}
    assert added and "assistant" in kinds and "user" not in kinds
    import hashlib

    digest = hashlib.sha256(kept["before"]).hexdigest()
    assert session_records._kept(kept["after"], kept["size"], digest) is None


# --- bare mode and a session on disk: the API-key route without a store --------


async def test_bare_mode_with_a_session_on_disk_sends_the_history_exactly(runtime):
    gateway = runtime.serve(Reply(tool_use("bash", "toolu_d1", command="pwd")))
    spied: list[Any] = []
    real = session_resume.materialize_resume_session

    async def spy(options: Any) -> Any:
        spied.append(await real(options))
        return spied[-1]

    session_resume.materialize_resume_session = spy  # type: ignore[assignment]
    try:
        out = await single_inference(
            CONVERSATION,
            tools=[BASH],
            options=runtime.bare(),
            session_records=runtime.root / "records",
            **ON_DISK,
        )
    finally:
        session_resume.materialize_resume_session = real  # type: ignore[assignment]
    assert [c["name"] for c in out.tool_calls] == ["bash"]
    [request] = gateway.requests
    assert [t["name"] for t in request["tools"]] == ["bash"]
    assert [m["role"] for m in request["messages"]] == ["user", "assistant", "user"]
    assert "<system-reminder>" not in json.dumps(request["messages"])
    assert plain(request["messages"])[1]["content"][1]["name"] == "bash"
    # No temporary configuration directory was built, and nothing is left.
    assert spied == [None] or spied == []
    assert session_files(runtime) == []
    assert list((runtime.root / "records").iterdir()) == []
