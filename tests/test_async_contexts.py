"""A client can move between tasks within the event loop that owns its pipes.

Exercise the real SubprocessCLITransport with a stand-in CLI on asyncio and trio.
"""

import sys
import textwrap
from pathlib import Path

import anyio
import pytest
from anyio.from_thread import start_blocking_portal

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    CLIConnectionError,
    TextBlock,
)

pytestmark = pytest.mark.anyio

# The stand-in CLI is a shebang script, and the transport execs it directly.
posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="spawns a shebang script"
)

# A stand-in `claude` CLI: answers `-v`, answers the initialize control request,
# and echoes every user message back as an assistant turn plus a result. It
# stays alive until stdin EOF, so one process serves several turns.
FAKE_CLI = textwrap.dedent(
    """
    #!/usr/bin/env python3
    import json, sys

    if "-v" in sys.argv or "--version" in sys.argv:
        print("2.0.0 (Claude Code)")
        sys.exit(0)

    turns = 0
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
                                           "response": {"commands": [],
                                                        "output_style": "default"}}}),
                  flush=True)
            continue
        if msg.get("type") == "user":
            turns += 1
            text = msg["message"]["content"]
            print(json.dumps({"type": "assistant",
                              "message": {"role": "assistant",
                                          "content": [{"type": "text",
                                                       "text": f"echo:{text}"}],
                                          "model": "fake-model"}}), flush=True)
            print(json.dumps({"type": "result", "subtype": "success",
                              "duration_ms": 1, "duration_api_ms": 1,
                              "is_error": False, "num_turns": turns,
                              "session_id": "s", "total_cost_usd": 0.0}), flush=True)
    """
).lstrip()


@pytest.fixture
def fake_cli_options(tmp_path: Path) -> ClaudeAgentOptions:
    script = tmp_path / "fake_claude.py"
    script.write_text(FAKE_CLI)
    script.chmod(0o755)
    return ClaudeAgentOptions(cli_path=str(script))


async def _one_turn(client: ClaudeSDKClient, prompt: str) -> list[str]:
    """Send ``prompt`` and collect the reply's text, one turn."""
    await client.query(prompt)
    texts: list[str] = []
    async for message in client.receive_response():
        if isinstance(message, AssistantMessage):
            texts.extend(b.text for b in message.content if isinstance(b, TextBlock))
    return texts


@posix_only
async def test_turn_in_a_later_task_group_than_connect(
    fake_cli_options: ClaudeAgentOptions,
) -> None:
    """connect() in one task group, the turn in a separate, later one.

    The shape reported from FastAPI-style code: a dependency connects, its
    scope exits, and the request handler runs in a group of its own.
    """
    client = ClaudeSDKClient(options=fake_cli_options)
    async with anyio.create_task_group() as tg:
        tg.start_soon(client.connect)

    texts: list[str] = []
    async with anyio.create_task_group() as tg:

        async def turn() -> None:
            texts.extend(await _one_turn(client, "hello"))

        tg.start_soon(turn)

    assert texts == ["echo:hello"]
    await client.disconnect()


@posix_only
async def test_two_turns_from_two_different_tasks(
    fake_cli_options: ClaudeAgentOptions,
) -> None:
    """The "second request hangs forever" report: two turns, two tasks, one
    client, neither of them the task that connected."""
    async with ClaudeSDKClient(options=fake_cli_options) as client:
        collected: list[list[str]] = []

        async def turn(prompt: str) -> None:
            collected.append(await _one_turn(client, prompt))

        async with anyio.create_task_group() as tg:
            tg.start_soon(turn, "first")
        async with anyio.create_task_group() as tg:
            tg.start_soon(turn, "second")

        assert collected == [["echo:first"], ["echo:second"]]


@posix_only
async def test_disconnect_from_a_different_task_than_connect(
    fake_cli_options: ClaudeAgentOptions,
) -> None:
    """Teardown from a foreign task used to hit anyio's cancel-scope task
    affinity; it must just close."""
    client = ClaudeSDKClient(options=fake_cli_options)
    await client.connect()
    assert await _one_turn(client, "hi") == ["echo:hi"]

    async with anyio.create_task_group() as tg:
        tg.start_soon(client.disconnect)

    assert client._query is None


@posix_only
async def test_query_from_the_parent_while_a_child_task_reads(
    fake_cli_options: ClaudeAgentOptions,
) -> None:
    """Reader and writer in different tasks at the same time, over real pipes.

    test_streaming_client.py::test_concurrent_send_receive covers this against
    a mock; a mock cannot tell whether the subprocess pipes tolerate it.
    """
    async with ClaudeSDKClient(options=fake_cli_options) as client:
        received: list[str] = []

        async def reader() -> None:
            async for message in client.receive_response():
                if isinstance(message, AssistantMessage):
                    received.extend(
                        b.text for b in message.content if isinstance(b, TextBlock)
                    )

        async with anyio.create_task_group() as tg:
            tg.start_soon(reader)
            await client.query("concurrent")

        assert received == ["echo:concurrent"]


@posix_only
@pytest.mark.parametrize("backend", ["asyncio", "trio"])
@pytest.mark.parametrize("wait_for_background_agents", [False, True])
def test_reuse_on_a_second_event_loop_raises(
    backend: str, tmp_path: Path, wait_for_background_agents: bool
) -> None:
    """A rejected call from another loop must leave the connection usable."""
    script = tmp_path / "fake_claude.py"
    script.write_text(FAKE_CLI)
    script.chmod(0o755)
    client = ClaudeSDKClient(
        options=ClaudeAgentOptions(
            cli_path=str(script), wait_for_background_agents=wait_for_background_agents
        )
    )

    async def check_other_loop() -> None:
        with anyio.fail_after(5):
            with pytest.raises(CLIConnectionError, match="different event loop"):
                await client.query("second")
            # The background-agent path reads frames directly.
            with pytest.raises(CLIConnectionError, match="different event loop"):
                async for _ in client.receive_response():
                    pass
            with pytest.raises(CLIConnectionError, match="different event loop"):
                await client.set_model("other")
            with pytest.raises(CLIConnectionError, match="different event loop"):
                await client.connect()
            # This reads the cached initialization result.
            assert await client.get_server_info() == {
                "commands": [],
                "output_style": "default",
            }

    # Keep the original loop alive so it can reap its own subprocess.
    with start_blocking_portal(backend=backend) as owner:
        owner.call(client.connect)
        try:
            assert owner.call(_one_turn, client, "first") == ["echo:first"]
            anyio.run(check_other_loop, backend=backend)
            assert owner.call(_one_turn, client, "third") == ["echo:third"]
        finally:
            owner.call(client.disconnect)
