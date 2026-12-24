"""Transcript lines the CLI sends after its input ends still reach the SessionStore.

``disconnect()``, or leaving ``query()`` early, closes the CLI's input. The CLI then
finishes what it is doing and sends its last ``transcript_mirror`` frames. The
stand-in CLI below does the same.
"""

import asyncio
import sys
import textwrap
from pathlib import Path

import anyio
import pytest

from claude_agent_sdk import (
    ClaudeAgentOptions,
    ClaudeSDKClient,
    InMemorySessionStore,
    SessionKey,
    SessionStoreEntry,
    query,
)
from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(sys.platform == "win32", reason="spawns a shebang script"),
]

FAKE_CLI = textwrap.dedent(
    """
    #!/usr/bin/env python3
    import json, os, sys, time

    if "-v" in sys.argv or "--version" in sys.argv:
        print("2.0.0 (Claude Code)")
        sys.exit(0)

    transcript = os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "projects", "p", "s.jsonl")

    def send(**message):
        print(json.dumps(message), flush=True)

    def mirror(uuid):
        send(type="transcript_mirror", filePath=transcript,
             entries=[{"type": "assistant", "uuid": uuid}])

    def reply(text):
        send(type="assistant", session_id="s", message={"role": "assistant",
             "model": "m", "content": [{"type": "text", "text": text}]})

    for line in sys.stdin:
        message = json.loads(line)
        if message["type"] == "control_request":
            send(type="control_response", response={"subtype": "success",
                 "request_id": message["request_id"], "response": {}})
        elif message["type"] == "user":
            mirror("first")
            for _ in range(int(os.environ.get("REPLIES", "1"))):
                reply("hello")
            mirror("after the replies")

    time.sleep(float(os.environ.get("BUSY_SECONDS", "0.2")))
    reply("x" * int(os.environ.get("LAST_REPLY_CHARS", "10")))
    mirror("while exiting")
    """
).lstrip()

EVERYTHING = ["first", "after the replies", "while exiting"]


@pytest.fixture
def store() -> InMemorySessionStore:
    return InMemorySessionStore()


def _options(
    tmp_path: Path, store: InMemorySessionStore, **env: str
) -> ClaudeAgentOptions:
    script = tmp_path / "fake_claude.py"
    script.write_text(FAKE_CLI)
    script.chmod(0o755)
    return ClaudeAgentOptions(
        cli_path=str(script),
        env={"CLAUDE_CONFIG_DIR": str(tmp_path), **env},
        session_store=store,
    )


def _stored(store: InMemorySessionStore) -> list[str]:
    entries = store.get_entries({"project_key": "p", "session_id": "s"})
    return [entry["uuid"] for entry in entries]


async def test_disconnect_after_the_first_message(
    tmp_path: Path, store: InMemorySessionStore
) -> None:
    async with ClaudeSDKClient(_options(tmp_path, store)) as client:
        await client.query("hi")
        async for _ in client.receive_messages():
            break
    assert _stored(store) == EVERYTHING


async def test_leaving_query_after_the_first_message(
    tmp_path: Path, store: InMemorySessionStore
) -> None:
    messages = query(prompt="hi", options=_options(tmp_path, store))
    async for _ in messages:
        break
    await messages.aclose()  # type: ignore[attr-defined]
    # The generator inside query() is closed a little later (#1377).
    with anyio.move_on_after(5):
        while _stored(store) != EVERYTHING:
            await anyio.sleep(0.05)
    assert _stored(store) == EVERYTHING


async def test_cancelled_client_context(
    tmp_path: Path, store: InMemorySessionStore
) -> None:
    with anyio.CancelScope() as scope:
        async with ClaudeSDKClient(_options(tmp_path, store)) as client:
            await client.query("hi")
            async for _ in client.receive_messages():
                scope.cancel()
                await anyio.sleep(30)  # raises immediately
    assert scope.cancelled_caught
    assert _stored(store) == EVERYTHING


@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_disconnect_cancelled_by_asyncio_during_a_write(tmp_path: Path) -> None:
    """The write goes on, so the store has no gap before the last line."""

    class SlowStore(InMemorySessionStore):
        async def append(
            self, key: SessionKey, entries: list[SessionStoreEntry]
        ) -> None:
            await anyio.sleep(0.5)
            await super().append(key, entries)

    store = SlowStore()
    client = ClaudeSDKClient(_options(tmp_path, store))
    await client.connect()
    await client.query("hi")
    async for _ in client.receive_messages():
        break
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(client.disconnect(), 0.1)
    with anyio.move_on_after(5):
        while "while exiting" not in _stored(store):
            await anyio.sleep(0.05)
    assert _stored(store) == EVERYTHING


async def test_the_message_stream_is_full(
    tmp_path: Path, store: InMemorySessionStore
) -> None:
    """The reader waits for room to deliver a reply that nobody will read."""
    async with ClaudeSDKClient(_options(tmp_path, store, REPLIES="300")) as client:
        await client.query("hi")
        assert client._query is not None
        stream = client._query._message_receive
        with anyio.fail_after(10):
            while not stream.statistics().tasks_waiting_send:
                await anyio.sleep(0.01)
    assert _stored(store) == EVERYTHING


async def test_a_long_last_reply_does_not_block_the_exit(
    tmp_path: Path, store: InMemorySessionStore
) -> None:
    """It is longer than a pipe holds, so the CLI can only exit if it is read."""
    options = _options(tmp_path, store, LAST_REPLY_CHARS="900000")
    async with ClaudeSDKClient(options) as client:
        assert isinstance(client._transport, SubprocessCLITransport)
        process = client._transport._process
        assert process is not None
        await client.query("hi")
    assert process.returncode == 0  # it did not have to be stopped
    assert _stored(store) == EVERYTHING


async def test_a_loop_in_another_task_ends_after_the_last_write(
    tmp_path: Path, store: InMemorySessionStore
) -> None:
    client = ClaudeSDKClient(_options(tmp_path, store))
    await client.connect()
    stored_when_the_loop_ended: list[str] = []

    async def read() -> None:
        async for _ in client.receive_messages():
            pass
        stored_when_the_loop_ended.extend(_stored(store))

    async with anyio.create_task_group() as tg:
        tg.start_soon(read)
        await client.query("hi")
        await client.disconnect()
    assert stored_when_the_loop_ended == EVERYTHING


async def test_a_transport_can_reconnect_after_its_cli_was_stopped(
    tmp_path: Path, store: InMemorySessionStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reader sees the CLI's exit code after close() has reset the transport."""
    monkeypatch.setattr(
        "claude_agent_sdk._internal.transport.subprocess_cli._EXIT_GRACE_SECONDS", 0.2
    )
    options = _options(tmp_path, store, BUSY_SECONDS="60")
    transport = SubprocessCLITransport(prompt="", options=options)
    for _ in range(2):
        async with ClaudeSDKClient(options, transport=transport) as client:
            await client.query("hi")
