"""receive_response() across turns run for finished background tasks.

With stdin open, the CLI runs a background task's completion as a turn of its
own, ending in its own result. A CLI that reports session state stays
``running`` while such a turn is owed and reports ``idle`` once it is not.
With ``ClaudeAgentOptions.wait_for_background_agents`` set, receive_response()
reads up to that ``idle``. Without state events, or with the option off (the
default), it ordinarily stops at the first result.
"""

import json
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any
from unittest.mock import patch

import anyio
import pytest

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ResultMessage,
    SystemMessage,
)
from claude_agent_sdk._errors import ProcessError, ResultError
from claude_agent_sdk._internal.message_parser import parse_message
from claude_agent_sdk._internal.query import Query, run_end_ceiling_seconds
from claude_agent_sdk._internal.transport import Transport

SID = "sess-1"
BG_ORIGIN = {"kind": "task-notification", "producer": "session-task"}


def init() -> dict[str, Any]:
    return {"type": "system", "subtype": "init", "session_id": SID, "uuid": "u"}


def assistant(text: str, parent: str | None = None) -> dict[str, Any]:
    return {
        "type": "assistant",
        "message": {"content": [{"type": "text", "text": text}], "model": "m"},
        "parent_tool_use_id": parent,
        "session_id": SID,
    }


def result(text: str, origin: dict[str, Any] | None = None) -> dict[str, Any]:
    r: dict[str, Any] = {
        "type": "result",
        "subtype": "success",
        "duration_ms": 1,
        "duration_api_ms": 1,
        "is_error": False,
        "num_turns": 1,
        "session_id": SID,
        "result": text,
        "total_cost_usd": 0.0,
    }
    if origin:
        r["origin"] = origin
    return r


def state(value: str, host_only: bool = True) -> dict[str, Any]:
    frame: dict[str, Any] = {
        "type": "system",
        "subtype": "session_state_changed",
        "state": value,
        "uuid": "s",
        "session_id": SID,
    }
    if host_only:
        frame["sdk_host_only"] = True
    return frame


def task_started() -> dict[str, Any]:
    return {
        "type": "system",
        "subtype": "task_started",
        "task_id": "t1",
        "task_type": "local_agent",
        "description": "bg research",
        "uuid": "u1",
        "session_id": SID,
    }


def task_notification() -> dict[str, Any]:
    return {
        "type": "system",
        "subtype": "task_notification",
        "task_id": "t1",
        "status": "completed",
        "output_file": "/tmp/x",
        "summary": "done",
        "uuid": "u2",
        "session_id": SID,
    }


class ScriptedCLI(Transport):
    """Replays one script per prompt written.

    A script is a list of frames; a float in it pauses the stream that many
    seconds; an Exception in it fails the stream; a callable in it is called
    with the transport when the prompt is written and gives the frame.
    """

    def __init__(self, *scripts: list[Any]) -> None:
        self._scripts = list(scripts)
        self._send, self._recv = anyio.create_memory_object_stream[Any](1000)
        self.prompts: list[dict[str, Any]] = []
        self.raw: list[str] = []

    async def connect(self) -> None:
        pass

    def is_ready(self) -> bool:
        return True

    async def end_input(self) -> None:
        pass

    async def close(self) -> None:
        self._send.close()

    def finish(self) -> None:
        """End stdout, as a CLI exiting would."""
        self._send.close()

    async def write(self, data: str) -> None:
        msg = json.loads(data)
        if msg.get("type") == "control_request":
            await self._send.send(
                {
                    "type": "control_response",
                    "response": {
                        "subtype": "success",
                        "request_id": msg["request_id"],
                        "response": {},
                    },
                }
            )
        elif msg.get("type") == "user":
            self.raw.append(data)
            self.prompts.append(msg)
            for step in self._scripts.pop(0):
                await self._send.send(step(self) if callable(step) else step)

    def uuids(self, *indexes: int) -> list[str]:
        return [self.prompts[i]["uuid"] for i in indexes]

    async def read_messages(self) -> AsyncIterator[dict[str, Any]]:
        async for step in self._recv:
            if isinstance(step, float):
                await anyio.sleep(step)
            elif isinstance(step, Exception):
                raise step
            else:
                yield step


def describe(msg: Any) -> str:
    if isinstance(msg, ResultMessage):
        return f"result:{msg.result}"
    if isinstance(msg, AssistantMessage):
        return f"assistant:{msg.content[0].text}"  # type: ignore[union-attr]
    if isinstance(msg, SystemMessage):
        if msg.subtype == "session_state_changed":
            return f"state:{msg.data['state']}"
        return msg.subtype
    return type(msg).__name__


def run_on_both_backends(test: Callable[[], Awaitable[None]]) -> None:
    anyio.run(test)
    anyio.run(test, backend="trio")


def opted_in(**kwargs: Any) -> ClaudeAgentOptions:
    return ClaudeAgentOptions(wait_for_background_agents=True, **kwargs)


async def collect(client: ClaudeSDKClient) -> list[str]:
    with anyio.fail_after(5):
        return [describe(m) async for m in client.receive_response()]


async def first_result(client: ClaudeSDKClient) -> list[str]:
    """Read like a caller that stops at its first result, leaving the rest."""
    seen: list[str] = []
    with anyio.fail_after(5):
        async for m in client.receive_response():
            seen.append(describe(m))
            if isinstance(m, ResultMessage):
                break
    return seen


async def drain(client: ClaudeSDKClient, seconds: float = 0.1) -> list[str]:
    seen: list[str] = []
    with anyio.move_on_after(seconds):
        async for m in client.receive_messages():
            seen.append(describe(m))
    return seen


# The wire shape of the problem: turn 1 launches a background agent and ends while
# it runs; its completion runs as a turn of its own (result with a
# task-notification origin) before the host's second prompt is answered.
BACKGROUND_TURN = [
    task_notification(),
    init(),
    assistant("The background agent found X"),
    result("BACKGROUND_FOLLOWUP", origin=BG_ORIGIN),
]
LAUNCH_TURN = [
    init(),
    assistant("Launching background agent"),
    task_started(),
    result("LAUNCHED"),
]
PROMPT_2_TURN = [init(), assistant("Answer to prompt 2"), result("ANSWER_2")]


def test_old_cli_without_state_events_stops_at_first_result() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(LAUNCH_TURN + BACKGROUND_TURN, PROMPT_2_TURN)
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("start a background agent")
            assert await collect(client) == [
                "init",
                "assistant:Launching background agent",
                "task_started",
                "result:LAUNCHED",
            ]
            await client.query("prompt 2")
            # Unchanged behavior: with no state to go on, the background
            # turn's result ends the next call.
            assert (await collect(client))[-1] == "result:BACKGROUND_FOLLOWUP"

    anyio.run(_test)


UNFINISHED_AT_RESUME = {
    **task_notification(),
    "status": "stopped",
    "reason": "unfinished_at_resume",
}
RESUME_TASK_RESULT = {
    **result("", origin={"kind": "task-notification"}),
    "num_turns": 0,
    "duration_api_ms": 0,
}


@pytest.mark.parametrize(
    "resume_options",
    [{"resume": SID}, {"extra_args": {"resume": SID}}],
    ids=["resume-option", "resume-flag"],
)
def test_resume_response_waits_for_the_prompt_after_an_unfinished_task(
    resume_options: dict[str, Any],
) -> None:
    """Replay the order emitted by CLI 2.1.358 after its process was killed."""

    async def _test() -> None:
        transport = ScriptedCLI(
            [UNFINISHED_AT_RESUME, init(), RESUME_TASK_RESULT, *PROMPT_2_TURN]
        )
        async with ClaudeSDKClient(
            options=ClaudeAgentOptions(**resume_options), transport=transport
        ) as client:
            await client.query("prompt 2")
            assert await collect(client) == [
                "task_notification",
                "init",
                "init",
                "assistant:Answer to prompt 2",
                "result:ANSWER_2",
            ]

    run_on_both_backends(_test)


def test_resume_response_yields_the_unfinished_task_result_without_a_prompt() -> None:
    async def _test() -> None:
        transport = ScriptedCLI()
        async with ClaudeSDKClient(
            options=ClaudeAgentOptions(resume=SID), transport=transport
        ) as client:
            for frame in (UNFINISHED_AT_RESUME, init(), RESUME_TASK_RESULT):
                await transport._send.send(frame)
            assert await collect(client) == ["task_notification", "init", "result:"]

    anyio.run(_test)


def test_one_resume_notification_does_not_mask_a_second_result() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [
                UNFINISHED_AT_RESUME,
                init(),
                RESUME_TASK_RESULT,
                init(),
                {**RESUME_TASK_RESULT, "uuid": "another-result"},
            ]
        )
        async with ClaudeSDKClient(
            options=ClaudeAgentOptions(resume=SID), transport=transport
        ) as client:
            await client.query("prompt 2")
            with anyio.fail_after(2):
                results = [
                    message
                    async for message in client.receive_response()
                    if isinstance(message, ResultMessage)
                ]
            assert [message.uuid for message in results] == ["another-result"]

    anyio.run(_test)


@pytest.mark.parametrize(
    "intervening",
    [{**task_notification(), "task_id": "another-task"}, assistant("A new turn")],
    ids=["another-task", "main-turn-output"],
)
def test_intervening_frame_clears_the_resume_marker(
    intervening: dict[str, Any],
) -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [UNFINISHED_AT_RESUME, intervening, init(), RESUME_TASK_RESULT]
        )
        async with ClaudeSDKClient(
            options=ClaudeAgentOptions(resume=SID), transport=transport
        ) as client:
            await client.query("prompt 2")
            assert (await collect(client))[-1] == "result:"

    anyio.run(_test)


@pytest.mark.parametrize(
    "notification, result_frame",
    [
        (task_notification(), RESUME_TASK_RESULT),
        (UNFINISHED_AT_RESUME, {**RESUME_TASK_RESULT, "is_error": True}),
        (UNFINISHED_AT_RESUME, {**RESUME_TASK_RESULT, "origin": {"kind": "human"}}),
        (UNFINISHED_AT_RESUME, {**RESUME_TASK_RESULT, "origin": None}),
        (UNFINISHED_AT_RESUME, {**RESUME_TASK_RESULT, "user_message_uuid": "prompt-2"}),
        (
            UNFINISHED_AT_RESUME,
            {**RESUME_TASK_RESULT, "user_message_uuids": ["prompt-2"]},
        ),
        (UNFINISHED_AT_RESUME, {**RESUME_TASK_RESULT, "structured_output": {}}),
        (UNFINISHED_AT_RESUME, {**RESUME_TASK_RESULT, "stop_reason": "end_turn"}),
        (
            UNFINISHED_AT_RESUME,
            {**RESUME_TASK_RESULT, "permission_denials": [{"tool_name": "Bash"}]},
        ),
    ],
)
def test_default_resume_response_preserves_other_zero_turn_results(
    notification: dict[str, Any], result_frame: dict[str, Any]
) -> None:
    async def _test() -> None:
        transport = ScriptedCLI([notification, init(), result_frame])

        async def prompts() -> AsyncIterator[dict[str, Any]]:
            yield {
                "type": "user",
                "uuid": "prompt-2",
                "message": {"role": "user", "content": "prompt 2"},
            }

        async with ClaudeSDKClient(
            options=ClaudeAgentOptions(resume=SID), transport=transport
        ) as client:
            await client.query(prompts())
            with anyio.fail_after(2):
                messages = [message async for message in client.receive_response()]
            assert messages[-1] == parse_message(result_frame)

    anyio.run(_test)


def test_receive_messages_still_yields_the_unfinished_task_result() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [UNFINISHED_AT_RESUME, init(), RESUME_TASK_RESULT, *PROMPT_2_TURN]
        )
        async with ClaudeSDKClient(
            options=ClaudeAgentOptions(resume=SID), transport=transport
        ) as client:
            await client.query("prompt 2")
            assert await drain(client) == [
                "task_notification",
                "init",
                "result:",
                "init",
                "assistant:Answer to prompt 2",
                "result:ANSWER_2",
            ]

    anyio.run(_test)


def test_waits_for_idle_after_background_turn() -> None:
    """The CLI's print host order: 'idle' follows the last result.

    Every frame of a prompt is queued at once, so the reader is at the final
    'idle' before the consumer reaches the first result: the state that
    counts is the consumer's, not the reader's.
    """

    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), *LAUNCH_TURN, *BACKGROUND_TURN, state("idle")],
            [state("running"), *PROMPT_2_TURN, state("idle")],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("start a background agent")
            assert await collect(client) == [
                "init",
                "assistant:Launching background agent",
                "task_started",
                "result:LAUNCHED",
                "task_notification",
                "init",
                "assistant:The background agent found X",
                "result:BACKGROUND_FOLLOWUP",
            ]
            await client.query("prompt 2")
            assert await collect(client) == [
                "init",
                "assistant:Answer to prompt 2",
                "result:ANSWER_2",
            ]
            assert await drain(client) == []

    run_on_both_backends(_test)


def test_idle_just_before_the_owed_turns_result() -> None:
    """Hosts that flush 'idle' ahead of the result: the open turn's result ends it."""

    async def _test() -> None:
        background = BACKGROUND_TURN[:-1] + [state("idle"), BACKGROUND_TURN[-1]]
        transport = ScriptedCLI(
            [state("running"), *LAUNCH_TURN, *background],
            [state("running"), *PROMPT_2_TURN[:-1], state("idle"), PROMPT_2_TURN[-1]],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("start a background agent")
            got = await collect(client)
            assert got[3] == "result:LAUNCHED"
            assert got[-1] == "result:BACKGROUND_FOLLOWUP"
            await client.query("prompt 2")
            assert (await collect(client))[-1] == "result:ANSWER_2"

    anyio.run(_test)


def test_a_shell_notification_while_idle_does_not_end_the_wait() -> None:
    """Only a result or a session-state frame can end the wait on 'idle'.

    Here the CLI flushes 'idle' ahead of the owed turn's result, and a
    finished shell's task_notification arrives while the state still reads
    'idle'. Stopping on that notification would drop the rest of the turn.
    """

    async def _test() -> None:
        shell_done = {**task_notification(), "task_id": "shell-1", "uuid": "u3"}
        transport = ScriptedCLI(
            [
                state("running"),
                *LAUNCH_TURN,
                task_notification(),
                init(),
                state("idle"),
                shell_done,
                assistant("The background agent found X"),
                result("BACKGROUND_FOLLOWUP", origin=BG_ORIGIN),
            ]
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("start a background agent")
            assert (await collect(client))[-5:] == [
                "task_notification",
                "init",
                "task_notification",
                "assistant:The background agent found X",
                "result:BACKGROUND_FOLLOWUP",
            ]

    run_on_both_backends(_test)


def test_a_shell_that_finishes_after_idle_is_left_for_the_next_read() -> None:
    """The CLI does not stay 'running' for a background shell, so the response
    ends at 'idle'. The turn the shell's completion starts later is read by
    the next call, which ends at the next 'idle'."""

    async def _test() -> None:
        shell_done = {**task_notification(), "task_id": "shell-1", "uuid": "u3"}
        transport = ScriptedCLI(
            [
                state("running"),
                init(),
                result("STARTED_TESTS"),
                state("idle"),
                0.05,
                shell_done,
                state("running"),
                init(),
                assistant("The tests passed"),
                result("SHELL_FOLLOWUP", origin=BG_ORIGIN),
                state("idle"),
            ]
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("run the tests in the background")
            assert await collect(client) == ["init", "result:STARTED_TESTS"]
            assert await collect(client) == [
                "task_notification",
                "init",
                "assistant:The tests passed",
                "result:SHELL_FOLLOWUP",
            ]

    anyio.run(_test)


def test_returns_at_result_when_already_idle() -> None:
    async def _test() -> None:
        # 0.5 s pause after the result: returning must not wait on it.
        transport = ScriptedCLI(
            [state("running"), init(), state("idle"), result("DONE"), 0.5, init()]
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("hi")
            with anyio.fail_after(0.3):
                assert await collect(client) == ["init", "result:DONE"]

    anyio.run(_test)


def test_trailing_idle_is_consumed_and_a_stale_one_is_ignored() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), init(), result("ONE"), state("idle")],
            [state("running"), init(), result("TWO"), state("idle")],
            [state("running"), *PROMPT_2_TURN, state("idle")],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("one")
            assert await collect(client) == ["init", "result:ONE"]
            await client.query("two")
            # Breaking out at the result leaves this turn's 'idle' queued ...
            assert await first_result(client) == [
                "init",
                "result:TWO",
            ]
            # ... and the next call must not end on it.
            await client.query("prompt 2")
            assert await collect(client) == [
                "init",
                "assistant:Answer to prompt 2",
                "result:ANSWER_2",
            ]

    anyio.run(_test)


def test_off_by_default_stops_at_the_first_result() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), *LAUNCH_TURN, *BACKGROUND_TURN, state("idle")]
        )
        async with ClaudeSDKClient(transport=transport) as client:
            await client.query("start a background agent")
            assert await collect(client) == [
                "init",
                "assistant:Launching background agent",
                "task_started",
                "result:LAUNCHED",
            ]
            # As before, the background turn is left for the next read.
            assert await collect(client) == [
                "task_notification",
                "init",
                "assistant:The background agent found X",
                "result:BACKGROUND_FOLLOWUP",
            ]
            assert await drain(client) == []

    anyio.run(_test)


def test_off_by_default_stops_at_the_first_result_with_state_events_on() -> None:
    """Callers who asked for session-state events themselves
    (CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS) still get the old stop."""

    async def _test() -> None:
        transport = ScriptedCLI(
            [
                state("running", host_only=False),
                *LAUNCH_TURN,
                *BACKGROUND_TURN,
                state("idle", host_only=False),
            ]
        )
        async with ClaudeSDKClient(transport=transport) as client:
            await client.query("start a background agent")
            assert await collect(client) == [
                "state:running",
                "init",
                "assistant:Launching background agent",
                "task_started",
                "result:LAUNCHED",
            ]

    anyio.run(_test)


def test_off_by_default_writes_prompts_unchanged() -> None:
    async def _test() -> None:
        transport = ScriptedCLI([], [])

        async def prompts() -> AsyncIterator[dict[str, Any]]:
            yield {
                "type": "user",
                "message": {"role": "user", "content": "x"},
                "parent_tool_use_id": None,
            }

        async with ClaudeSDKClient(transport=transport) as client:
            await client.query("hi")
            await client.query(prompts())
        assert transport.raw == [
            json.dumps(
                {
                    "type": "user",
                    "message": {"role": "user", "content": "hi"},
                    "parent_tool_use_id": None,
                    "session_id": "default",
                }
            )
            + "\n",
            json.dumps(
                {
                    "type": "user",
                    "message": {"role": "user", "content": "x"},
                    "parent_tool_use_id": None,
                    "session_id": "default",
                }
            )
            + "\n",
        ]

    anyio.run(_test)


def test_off_by_default_the_reader_drops_host_only_frames() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), init(), result("ONE"), state("idle")]
        )
        async with ClaudeSDKClient(transport=transport) as client:
            await client.query("one")
            assert client._query is not None
            await anyio.sleep(0.2)
            # Read the stream raw, below every consumer-side filter.
            frames: list[str] = []
            while True:
                try:
                    frame = client._query._message_receive.receive_nowait()
                except anyio.WouldBlock:
                    break
                frames.append(frame["type"])
            assert frames == ["system", "result"]

    anyio.run(_test)


def test_state_frames_hidden_unless_caller_opted_in() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), init(), result("ONE"), state("idle")],
            [
                state("running", host_only=False),
                init(),
                result("TWO"),
                state("idle", host_only=False),
            ],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("one")
            assert await collect(client) == ["init", "result:ONE"]
            # Unmarked frames (CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS set by
            # the caller) are the caller's, including the 'idle' that ends
            # the response.
            await client.query("two")
            assert await collect(client) == [
                "state:running",
                "init",
                "result:TWO",
                "state:idle",
            ]

    anyio.run(_test)


def test_receive_messages_hides_host_only_frames() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), init(), result("ONE"), state("idle")]
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("one")
            assert await drain(client) == ["init", "result:ONE"]

    anyio.run(_test)


def test_back_to_back_prompts_each_get_their_own_response() -> None:
    """The CLI reports 'idle' once its queue drains, not after every turn."""

    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), init(), assistant("a1"), result("A")],
            [init(), assistant("b1"), result("B"), state("idle")],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("a")
            await client.query("b")
            assert await collect(client) == ["init", "assistant:a1", "result:A"]
            assert await collect(client) == ["init", "assistant:b1", "result:B"]

    anyio.run(_test)


def test_result_with_queued_turns_ends_the_response() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [
                state("running"),
                init(),
                {**result("A"), "queued_turn_count": 1},
                init(),
                result("B"),
                state("idle"),
            ]
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("a")
            assert await collect(client) == ["init", "result:A"]

    anyio.run(_test)


def test_prompt_sent_from_the_loop_body_ends_the_wait() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), *LAUNCH_TURN],
            [*BACKGROUND_TURN, *PROMPT_2_TURN, state("idle")],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("start a background agent")
            first: list[str] = []
            with anyio.fail_after(2):
                async for m in client.receive_response():
                    first.append(describe(m))
                    if isinstance(m, ResultMessage):
                        await client.query("prompt 2")
            assert first[-1] == "result:LAUNCHED"
            got = await collect(client)
            assert [m for m in got if m.startswith("result:")] == [
                "result:BACKGROUND_FOLLOWUP",
                "result:ANSWER_2",
            ]

    anyio.run(_test)


def test_prompt_sent_from_another_task_wakes_the_wait() -> None:
    async def _test() -> None:
        # The second prompt's frames come 1 s after it is written, so only
        # the prompt being written can end the wait in time.
        transport = ScriptedCLI(
            [state("running"), *LAUNCH_TURN],
            [1.0, *PROMPT_2_TURN, state("idle")],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("start a background agent")
            seen: list[str] = []

            async def consume() -> None:
                async for m in client.receive_response():
                    seen.append(describe(m))

            async with anyio.create_task_group() as tg:
                tg.start_soon(consume)
                with anyio.fail_after(2):
                    while "result:LAUNCHED" not in seen:
                        await anyio.sleep(0.01)
                sent = anyio.current_time()
                await client.query("prompt 2")
            assert anyio.current_time() - sent < 0.5
            assert seen[-1] == "result:LAUNCHED"
            assert (await collect(client))[-1] == "result:ANSWER_2"

    run_on_both_backends(_test)


def test_background_result_ahead_of_the_callers_answer_is_read_through() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), *LAUNCH_TURN],
            [
                *BACKGROUND_TURN[:-1],
                {**BACKGROUND_TURN[-1], "queued_turn_count": 1},
                *PROMPT_2_TURN,
                state("idle"),
            ],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("start a background agent")
            got = await first_result(client)
            assert got[-1] == "result:LAUNCHED"
            await client.query("prompt 2")
            got = await collect(client)
            assert [m for m in got if m.startswith("result:")] == [
                "result:BACKGROUND_FOLLOWUP",
                "result:ANSWER_2",
            ]

    anyio.run(_test)


def test_idle_left_over_from_a_background_turn_does_not_end_the_next_call() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [
                state("running"),
                *LAUNCH_TURN[:-1],
                echo(LAUNCH_TURN[-1], 0),
                *BACKGROUND_TURN,
                state("idle"),
            ],
            [
                state("running"),
                *PROMPT_2_TURN[:-1],
                echo(PROMPT_2_TURN[-1], 1),
                state("idle"),
            ],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("start a background agent")
            got = await first_result(client)
            assert got[-1] == "result:LAUNCHED"
            await anyio.sleep(0.05)  # the background turn reaches the buffer
            await client.query("prompt 2")
            with anyio.fail_after(3):
                got = await collect(client)
            assert [m for m in got if m.startswith("result:")] == [
                "result:BACKGROUND_FOLLOWUP",
                "result:ANSWER_2",
            ]

    anyio.run(_test)


def test_a_result_naming_no_prompt_after_idle_does_not_stall_the_call() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), init(), echo(result("A"), 0), state("idle")],
            [state("idle"), result("NAMES_NO_PROMPT")],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("a")
            assert (await collect(client))[-1] == "result:A"
            await client.query("b")
            with (
                patch("claude_agent_sdk.client._IDLE_RESULT_GRACE_S", 0.05),
                anyio.fail_after(3),
            ):
                got = await collect(client)
            assert got[-1] == "result:NAMES_NO_PROMPT"

    anyio.run(_test)


def test_coalesced_prompts_still_keep_background_results_out_of_answers() -> None:
    """Two prompts answered by one turn leave the prompt count one too high.

    Calls then stop at their own answer, and a background turn is read by the
    next call on its way to that call's answer instead.
    """

    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), init(), result("A+B")],
            [],
            [state("running"), *LAUNCH_TURN, *BACKGROUND_TURN],
            [*PROMPT_2_TURN, state("idle")],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("a")
            await client.query("b")
            assert await collect(client) == ["init", "result:A+B"]
            await client.query("start a background agent")
            assert (await collect(client))[-1] == "result:LAUNCHED"
            await client.query("prompt 2")
            got = await collect(client)
            assert [m for m in got if m.startswith("result:")] == [
                "result:BACKGROUND_FOLLOWUP",
                "result:ANSWER_2",
            ]

    anyio.run(_test)


def test_idle_after_coalesced_prompts_resets_the_count() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), init(), result("A+B"), state("idle")],
            [],
            [state("running"), *LAUNCH_TURN, *BACKGROUND_TURN, state("idle")],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("a")
            await client.query("b")
            assert await collect(client) == ["init", "result:A+B"]
            assert await drain(client) == []  # takes the trailing 'idle'
            await client.query("start a background agent")
            assert (await collect(client))[-1] == "result:BACKGROUND_FOLLOWUP"

    anyio.run(_test)


def test_merged_batch_answers_every_prompt_it_lists() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), init()],
            [
                lambda cli: {
                    **result("A+B"),
                    "user_message_uuid": cli.uuids(1)[0],
                    "user_message_uuids": cli.uuids(0, 1),
                },
                state("idle"),
            ],
            [
                state("running"),
                *LAUNCH_TURN[:-1],
                echo(LAUNCH_TURN[-1], 2),
                *BACKGROUND_TURN,
                state("idle"),
            ],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("a")
            await client.query("b")
            assert await collect(client) == ["init", "result:A+B"]
            await client.query("start a background agent")
            assert (await collect(client))[-1] == "result:BACKGROUND_FOLLOWUP"

    anyio.run(_test)


def test_prompt_folded_into_a_background_turn_counts_as_answered() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), *LAUNCH_TURN],
            [
                *BACKGROUND_TURN[:-1],
                lambda cli: {
                    **BACKGROUND_TURN[-1],
                    "user_message_uuids": cli.uuids(1),
                },
                state("idle"),
            ],
            [
                state("running"),
                *LAUNCH_TURN[:-1],
                echo(LAUNCH_TURN[-1], 2),
                *BACKGROUND_TURN,
                state("idle"),
            ],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("start a background agent")
            got = await first_result(client)
            assert got[-1] == "result:LAUNCHED"
            await client.query("prompt 2, taken in by the background turn")
            assert (await collect(client))[-1] == "result:BACKGROUND_FOLLOWUP"
            await client.query("start another background agent")
            assert (await collect(client))[-1] == "result:BACKGROUND_FOLLOWUP"

    anyio.run(_test)


def test_prompts_carry_a_uuid_and_a_callers_uuid_is_kept() -> None:
    async def _test() -> None:
        transport = ScriptedCLI([], [])

        async def prompts() -> AsyncIterator[dict[str, Any]]:
            yield {
                "type": "user",
                "message": {"role": "user", "content": "x"},
                "parent_tool_use_id": None,
                "uuid": "mine",
            }

        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("hi")
            await client.query(prompts())
            assert client._query is not None
            assert client._query.unanswered_prompts == 2
        assert len(transport.prompts[0]["uuid"]) == 36
        assert transport.prompts[1]["uuid"] == "mine"

    anyio.run(_test)


def test_an_empty_uuid_is_replaced() -> None:
    async def _test() -> None:
        transport = ScriptedCLI([])

        async def prompts() -> AsyncIterator[dict[str, Any]]:
            yield {
                "type": "user",
                "message": {"role": "user", "content": "x"},
                "parent_tool_use_id": None,
                "uuid": "",
            }

        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query(prompts())
        assert len(transport.prompts[0]["uuid"]) == 36

    anyio.run(_test)


def test_only_user_messages_count_as_prompts() -> None:
    async def _test() -> None:
        query = Query(
            transport=ScriptedCLI(), is_streaming_mode=True, read_until_idle=True
        )
        other = {"type": "keep_alive"}
        assert query.track_prompt(other) is other
        assert query.unanswered_prompts == 0

    anyio.run(_test)


def test_a_prompt_that_cannot_be_written_is_not_counted() -> None:
    async def _test() -> None:
        query = Query(
            transport=ScriptedCLI(), is_streaming_mode=True, read_until_idle=True
        )
        unwritable = {"type": "user", "message": {"role": "user", "content": b"x"}}
        with pytest.raises(TypeError):
            query.track_prompt(unwritable)
        assert query.unanswered_prompts == 0
        assert query.prompts_written == 0

    anyio.run(_test)


def test_prompt_sent_ends_a_call_made_only_to_read_background_results() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), *LAUNCH_TURN, 0.05, *BACKGROUND_TURN],
            [*PROMPT_2_TURN, state("idle")],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("start a background agent")
            got = await first_result(client)
            assert got[-1] == "result:LAUNCHED"
            seen: list[str] = []

            async def consume() -> None:
                async for m in client.receive_response():
                    seen.append(describe(m))

            with anyio.fail_after(2):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(consume)
                    while "result:BACKGROUND_FOLLOWUP" not in seen:
                        await anyio.sleep(0.01)
                    await client.query("prompt 2")
            assert seen[-1] == "result:BACKGROUND_FOLLOWUP"
            assert (await collect(client))[-1] == "result:ANSWER_2"

    anyio.run(_test)


def test_draining_after_an_interrupt_between_turns_ends_at_idle() -> None:
    """A call is cut short while it waits for a background agent. interrupt()
    then stops the agent, and the CLI goes idle with no result to read. A
    prompt sent at once is still answered."""

    async def _test(drain_first: bool) -> None:
        transport = ScriptedCLI(
            [state("running"), *LAUNCH_TURN[:-1], echo(LAUNCH_TURN[-1], 0)],
            [state("running"), *PROMPT_2_TURN[:-1], echo(PROMPT_2_TURN[-1], 1)],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("start a background agent")
            with anyio.move_on_after(0.1):
                await collect(client)
            await client.interrupt()
            await transport._send.send({**task_notification(), "status": "stopped"})
            await transport._send.send(state("idle"))
            if drain_first:
                assert await collect(client) == ["task_notification"]
            await client.query("prompt 2")
            assert (await first_result(client))[-1] == "result:ANSWER_2"

    run_on_both_backends(lambda: _test(True))
    run_on_both_backends(lambda: _test(False))


def test_an_unread_idle_does_not_end_a_read_begun_before_the_next_prompt() -> None:
    """An idle ahead of any result can be left over from a call that stopped at
    its result. It ends nothing, unless interrupt() was called after that."""

    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), init(), echo(result("ONE"), 0), state("idle")],
            [state("running"), *PROMPT_2_TURN[:-1], echo(PROMPT_2_TURN[-1], 1)],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("one")
            await client.interrupt()
            assert await first_result(client) == ["init", "result:ONE"]
            seen: list[str] = []

            async def consume() -> None:
                seen.extend(await first_result(client))

            async with anyio.create_task_group() as tg:
                tg.start_soon(consume)
                await anyio.sleep(0.05)
                await client.query("prompt 2")
            assert seen[-1:] == ["result:ANSWER_2"]

    run_on_both_backends(_test)


def test_idle_in_an_open_turn_gets_a_short_grace() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), *LAUNCH_TURN, task_notification(), init(), state("idle")]
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("start a background agent")
            with patch("claude_agent_sdk.client._IDLE_RESULT_GRACE_S", 0.05):
                assert (await collect(client))[-1] == "init"

    anyio.run(_test)


@pytest.mark.parametrize("opted", [False, True])
def test_only_session_state_frames_are_hidden_as_host_only(opted: bool) -> None:
    """As before this option existed, only session-state frames marked
    sdk_host_only are kept from the caller."""

    async def _test() -> None:
        other = {"type": "system", "subtype": "other", "sdk_host_only": True}
        transport = ScriptedCLI(
            [state("running"), init(), other, result("ONE"), state("idle")]
        )
        options = opted_in() if opted else ClaudeAgentOptions()
        async with ClaudeSDKClient(options=options, transport=transport) as client:
            await client.query("one")
            transport.finish()
            assert await collect(client) == ["init", "other", "result:ONE"]

    anyio.run(_test)


def test_ceiling_ends_the_wait_when_idle_never_comes() -> None:
    """With no background agent tracked, the ceiling ends the wait."""

    async def _test() -> None:
        transport = ScriptedCLI([state("running"), init(), result("ONE")])
        options = opted_in(env={"CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS": "50"})
        async with ClaudeSDKClient(options=options, transport=transport) as client:
            await client.query("one")
            start = anyio.current_time()
            assert (await collect(client))[-1] == "result:ONE"
            assert 0.04 <= anyio.current_time() - start < 1

    run_on_both_backends(_test)


def test_idle_in_an_open_turn_without_its_result_is_bounded() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), *LAUNCH_TURN, task_notification(), init(), state("idle")]
        )
        options = opted_in(env={"CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS": "50"})
        async with ClaudeSDKClient(options=options, transport=transport) as client:
            await client.query("start a background agent")
            assert (await collect(client))[-1] == "init"

    anyio.run(_test)


def test_disconnect_while_waiting_ends_the_response() -> None:
    async def _test() -> None:
        transport = ScriptedCLI([state("running"), *LAUNCH_TURN])
        client = ClaudeSDKClient(options=opted_in(), transport=transport)
        await client.connect()
        await client.query("start a background agent")
        seen: list[str] = []

        async def consume() -> None:
            async for m in client.receive_response():
                seen.append(describe(m))

        with anyio.fail_after(2):
            async with anyio.create_task_group() as tg:
                tg.start_soon(consume)
                while "result:LAUNCHED" not in seen:
                    await anyio.sleep(0.01)
                await client.disconnect()
        assert seen[-1] == "result:LAUNCHED"

    run_on_both_backends(_test)


def test_disconnect_in_the_loop_body_ends_the_response() -> None:
    async def _test(stop_at: str) -> None:
        transport = ScriptedCLI([state("running"), *LAUNCH_TURN, *BACKGROUND_TURN])
        client = ClaudeSDKClient(options=opted_in(), transport=transport)
        await client.connect()
        await client.query("start a background agent")
        seen: list[str] = []
        with anyio.fail_after(2):
            async for m in client.receive_response():
                seen.append(describe(m))
                if seen[-1] == stop_at:
                    await client.disconnect()
        assert seen[-1] == stop_at

    # At the first result, as apps written for the default behavior may do, and
    # in the turn that handles the background agent.
    run_on_both_backends(lambda: _test("result:LAUNCHED"))
    run_on_both_backends(lambda: _test("assistant:The background agent found X"))


@pytest.mark.parametrize("opted", [False, True])
@pytest.mark.parametrize("read", ["receive_response", "receive_messages"])
def test_disconnect_in_the_loop_body_before_any_result(read: str, opted: bool) -> None:
    async def _test() -> None:
        transport = ScriptedCLI([init(), assistant("one"), assistant("two")])
        options = ClaudeAgentOptions(wait_for_background_agents=opted)
        client = ClaudeSDKClient(options=options, transport=transport)
        await client.connect()
        await client.query("hi")
        seen: list[str] = []
        with anyio.fail_after(2):
            async for m in getattr(client, read)():
                seen.append(describe(m))
                if seen[-1] == "assistant:one":
                    await client.disconnect()
        # What was already buffered is dropped.
        assert seen == ["init", "assistant:one"]

    run_on_both_backends(_test)


@pytest.mark.parametrize("opted", [False, True])
def test_disconnect_from_another_task_ends_a_busy_reader(opted: bool) -> None:
    """The reader is in its loop body, not waiting for a message, when another
    task disconnects."""

    async def _test() -> None:
        transport = ScriptedCLI([init(), assistant("one"), assistant("two")])
        options = ClaudeAgentOptions(wait_for_background_agents=opted)
        client = ClaudeSDKClient(options=options, transport=transport)
        await client.connect()
        await client.query("hi")
        busy, disconnected = anyio.Event(), anyio.Event()
        seen: list[str] = []

        async def consume() -> None:
            async for m in client.receive_response():
                seen.append(describe(m))
                busy.set()
                await disconnected.wait()

        with anyio.fail_after(2):
            async with anyio.create_task_group() as tg:
                tg.start_soon(consume)
                await busy.wait()
                await client.disconnect()
                disconnected.set()
        assert seen == ["init"]

    run_on_both_backends(_test)


def test_ceiling_counts_only_the_wait_between_turns() -> None:
    async def _test() -> None:
        # Ceiling 100 ms. The owed turn starts after 50 ms and then runs for
        # 300 ms; the host then answers a callback for 300 ms. Neither counts.
        transport = ScriptedCLI(
            [
                state("running"),
                *LAUNCH_TURN,
                0.05,
                task_notification(),
                init(),
                0.3,
                assistant("The background agent found X"),
                result("BACKGROUND_FOLLOWUP", origin=BG_ORIGIN),
                state("requires_action"),
                0.3,
                state("running"),
                init(),
                result("SECOND_FOLLOWUP", origin=BG_ORIGIN),
                state("idle"),
            ]
        )
        options = opted_in(env={"CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS": "100"})
        async with ClaudeSDKClient(options=options, transport=transport) as client:
            await client.query("start a background agent")
            got = await collect(client)
            assert [m for m in got if m.startswith("result:")] == [
                "result:LAUNCHED",
                "result:BACKGROUND_FOLLOWUP",
                "result:SECOND_FOLLOWUP",
            ]

    run_on_both_backends(_test)


def test_ceiling_zero_waits_without_limit() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), *LAUNCH_TURN, 0.2, *BACKGROUND_TURN, state("idle")]
        )
        options = opted_in(env={"CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS": "0"})
        async with ClaudeSDKClient(options=options, transport=transport) as client:
            await client.query("start a background agent")
            assert (await collect(client))[-1] == "result:BACKGROUND_FOLLOWUP"

    anyio.run(_test)


def test_stream_end_during_the_wait_returns_at_once() -> None:
    async def _test() -> None:
        # 'running', a result, then stdout ends with no 'idle'. The default
        # ceiling (10 min) must play no part.
        transport = ScriptedCLI([state("running"), *LAUNCH_TURN])
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("start a background agent")
            transport.finish()
            with anyio.fail_after(1):
                assert (await collect(client))[-1] == "result:LAUNCHED"

    anyio.run(_test)


def test_cli_exit_after_error_result_during_the_wait_raises_result_error() -> None:
    async def _test() -> None:
        error_result = {**result("API Error: overloaded"), "is_error": True}
        transport = ScriptedCLI(
            [
                state("running"),
                init(),
                error_result,
                ProcessError("Command failed", exit_code=1),
            ]
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("hi")
            seen: list[str] = []
            with anyio.fail_after(1), pytest.raises(ResultError, match="overloaded"):
                async for m in client.receive_response():
                    seen.append(describe(m))
            assert seen == ["init", "result:API Error: overloaded"]

    anyio.run(_test)


def test_error_during_the_wait_is_raised() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), *LAUNCH_TURN, RuntimeError("CLI crashed")]
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("start a background agent")
            seen: list[str] = []
            with pytest.raises(RuntimeError, match="CLI crashed"):
                async for m in client.receive_response():
                    seen.append(describe(m))
            assert seen[-1] == "result:LAUNCHED"

    anyio.run(_test)


def test_subagent_text_does_not_count_as_a_new_turn() -> None:
    """A subagent's assistant message between turns leaves 'idle' in charge."""

    async def _test() -> None:
        transport = ScriptedCLI(
            [
                state("running"),
                *LAUNCH_TURN,
                assistant("subagent progress", parent="toolu_1"),
                state("idle"),
                *PROMPT_2_TURN,
            ]
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("start a background agent")
            got = await collect(client)
            assert got[-2:] == ["result:LAUNCHED", "assistant:subagent progress"]

    anyio.run(_test)


def test_works_under_trio() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), *LAUNCH_TURN, *BACKGROUND_TURN, state("idle")]
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("start a background agent")
            assert (await collect(client))[-1] == "result:BACKGROUND_FOLLOWUP"

    anyio.run(_test, backend="trio")


def echo(result_frame: dict[str, Any], *prompts: int) -> Callable[[Any], Any]:
    """A result naming the prompts it answers, as current CLIs send it."""
    return lambda cli: {**result_frame, "user_message_uuids": cli.uuids(*prompts)}


def test_waits_for_idle_with_results_that_name_their_prompts() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [
                state("running"),
                *LAUNCH_TURN[:-1],
                echo(LAUNCH_TURN[-1], 0),
                *BACKGROUND_TURN,
                state("idle"),
            ],
            [
                state("running"),
                *PROMPT_2_TURN[:-1],
                echo(PROMPT_2_TURN[-1], 1),
                state("idle"),
            ],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("start a background agent")
            got = await collect(client)
            assert [m for m in got if m.startswith("result:")] == [
                "result:LAUNCHED",
                "result:BACKGROUND_FOLLOWUP",
            ]
            await client.query("prompt 2")
            assert (await collect(client))[-1] == "result:ANSWER_2"

    run_on_both_backends(_test)


def test_a_stale_idle_does_not_count_a_later_prompt_as_answered() -> None:
    """Prompts a and b are written together; the CLI answers a and goes idle
    before b reaches it. Reading a's result and then that idle must not take
    b as answered: b's own result still ends b's call (before the background
    turn), and a prompt sent during b's wait still ends that wait."""

    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), init(), echo(result("A"), 0), state("idle")],
            [
                state("running"),
                *LAUNCH_TURN[:-1],
                echo(LAUNCH_TURN[-1], 1),
                0.05,
                *BACKGROUND_TURN,
            ],
            [*PROMPT_2_TURN[:-1], echo(PROMPT_2_TURN[-1], 2), state("idle")],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("a")
            await client.query("start a background agent")
            assert await collect(client) == ["init", "result:A"]
            seen: list[str] = []

            async def consume() -> None:
                async for m in client.receive_response():
                    seen.append(describe(m))

            async with anyio.create_task_group() as tg:
                tg.start_soon(consume)
                with anyio.fail_after(2):
                    while "result:LAUNCHED" not in seen:
                        await anyio.sleep(0.01)
                await client.query("prompt 2")
            assert seen[-1] == "result:LAUNCHED"
            got = await collect(client)
            assert [m for m in got if m.startswith("result:")] == [
                "result:BACKGROUND_FOLLOWUP",
                "result:ANSWER_2",
            ]

    anyio.run(_test)


def test_a_result_that_names_other_prompts_does_not_answer_ours() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [
                state("running"),
                init(),
                {**result("NOT_OURS"), "user_message_uuids": ["someone-else"]},
                init(),
                echo(result("OURS"), 0),
                state("idle"),
            ]
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("hi")
            got = await collect(client)
            assert [m for m in got if m.startswith("result:")] == [
                "result:NOT_OURS",
                "result:OURS",
            ]
            assert client._query is not None
            assert client._query.unanswered_prompts == 0

    anyio.run(_test)


def test_a_result_naming_one_prompt_in_user_message_uuid_answers_it() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running")],
            [
                init(),
                lambda cli: {**result("B"), "user_message_uuid": cli.uuids(1)[0]},
            ],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("a")
            await client.query("b")
            assert client._query is not None
            first = client._query._pending_prompts.copy()
            assert await first_result(client) == ["init", "result:B"]
            # b is taken off, not the oldest prompt.
            assert list(client._query._pending_prompts) == [next(iter(first))]

    anyio.run(_test)


def test_once_results_list_prompts_a_result_listing_none_answers_none() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running")],
            [
                init(),
                echo(result("A"), 0),
                init(),
                result("UNLISTED"),
            ],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("a")
            await client.query("b")
            assert client._query is not None
            b_uuid = transport.uuids(1)[0]
            assert await first_result(client) == ["init", "result:A"]
            assert await first_result(client) == ["init", "result:UNLISTED"]
            assert list(client._query._pending_prompts) == [b_uuid]

    anyio.run(_test)


def done_with(prompt: int, how: str) -> Callable[[Any], Any]:
    """The CLI's report that it is done with a prompt."""
    return lambda cli: {
        "type": "command_lifecycle",
        "command_uuid": cli.uuids(prompt)[0],
        "state": how,
        "uuid": "c",
        "session_id": SID,
    }


def test_a_prompt_blocked_during_a_turn_does_not_stop_the_wait() -> None:
    """A UserPromptSubmit hook blocks a prompt sent during a turn. No result
    ever names that prompt."""

    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), init()],
            [
                done_with(1, "completed"),
                *LAUNCH_TURN[1:-1],
                echo(LAUNCH_TURN[-1], 0),
                done_with(0, "completed"),
                *BACKGROUND_TURN,
                state("idle"),
            ],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("start a background agent")
            await client.query("blocked")
            got = await collect(client)
            assert [m for m in got if m.startswith("result:")] == [
                "result:LAUNCHED",
                "result:BACKGROUND_FOLLOWUP",
            ]

    run_on_both_backends(_test)


def test_an_interrupted_turn_naming_no_prompt_does_not_stop_later_waits() -> None:
    async def _test() -> None:
        interrupted_turn = [
            state("running"),
            init(),
            {**result(""), "subtype": "error_during_execution", "is_error": True},
        ]
        transport = ScriptedCLI(
            [state("running"), init(), echo(result("A"), 0), state("idle")],
            [*interrupted_turn, done_with(1, "cancelled"), state("idle")],
            [
                state("running"),
                *LAUNCH_TURN[:-1],
                echo(LAUNCH_TURN[-1], 2),
                *BACKGROUND_TURN,
                state("idle"),
            ],
            [*interrupted_turn, done_with(3, "cancelled"), state("idle")],
        )
        async with ClaudeSDKClient(options=opted_in(), transport=transport) as client:
            await client.query("a")
            await collect(client)
            await client.query("to be interrupted")
            assert await first_result(client) == ["init", "result:"]
            await client.query("start a background agent")
            got = await collect(client)
            assert [m for m in got if m.startswith("result:")] == [
                "result:LAUNCHED",
                "result:BACKGROUND_FOLLOWUP",
            ]
            # Nor may the interrupted response wait for another answer.
            await client.query("to be interrupted")
            with anyio.fail_after(2):
                assert await collect(client) == ["init", "result:"]

    run_on_both_backends(_test)


@pytest.mark.parametrize("opted", [False, True])
def test_malformed_prompt_lists_are_ignored(opted: bool) -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [
                state("running"),
                init(),
                lambda cli: {
                    **result("A"),
                    "user_message_uuids": [
                        {"x": 1},
                        [2],
                        *[cli.prompts[0].get("uuid", "x")] * 2,
                    ],
                },
                state("idle"),
            ]
        )
        options = opted_in() if opted else ClaudeAgentOptions()
        async with ClaudeSDKClient(options=options, transport=transport) as client:
            await client.query("a")
            assert await collect(client) == ["init", "result:A"]

    anyio.run(_test)


def test_a_background_agent_still_running_outlasts_the_ceiling() -> None:
    """The ceiling does not cut off a tracked background agent still running."""

    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), *LAUNCH_TURN, 0.3, *BACKGROUND_TURN, state("idle")]
        )
        options = opted_in(env={"CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS": "50"})
        async with ClaudeSDKClient(options=options, transport=transport) as client:
            await client.query("start a background agent")
            assert (await collect(client))[-1] == "result:BACKGROUND_FOLLOWUP"

    run_on_both_backends(_test)


def test_an_agent_that_outlasts_the_ceiling_gets_a_full_ceiling_after_it() -> None:
    """Once the agent finishes, the turn that handles it gets the whole
    ceiling, not what was left of the window the agent outlasted."""

    async def _test() -> None:
        transport = ScriptedCLI(
            [
                state("running"),
                *LAUNCH_TURN,
                0.9,
                task_notification(),
                0.3,
                init(),
                assistant("The background agent found X"),
                result("BACKGROUND_FOLLOWUP", origin=BG_ORIGIN),
                state("idle"),
            ]
        )
        options = opted_in(env={"CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS": "500"})
        async with ClaudeSDKClient(options=options, transport=transport) as client:
            await client.query("start a background agent")
            assert (await collect(client))[-1] == "result:BACKGROUND_FOLLOWUP"

    run_on_both_backends(_test)


def test_the_ceiling_starts_over_when_the_last_agent_finishes() -> None:
    """With the agent done and no turn following, the ceiling ends the wait."""

    async def _test() -> None:
        transport = ScriptedCLI(
            [state("running"), *LAUNCH_TURN, 0.2, task_notification()]
        )
        options = opted_in(env={"CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS": "100"})
        async with ClaudeSDKClient(options=options, transport=transport) as client:
            await client.query("start a background agent")
            start = anyio.current_time()
            assert (await collect(client))[-1] == "task_notification"
            assert 0.25 <= anyio.current_time() - start < 1.5

    run_on_both_backends(_test)


def test_the_ceiling_waits_while_a_permission_request_is_open() -> None:
    async def _test() -> None:
        transport = ScriptedCLI(
            [
                state("running"),
                init(),
                state("requires_action"),
                result("ASKED"),
                0.3,
                state("running"),
                init(),
                result("AFTER_ANSWER", origin=BG_ORIGIN),
                state("idle"),
            ]
        )
        options = opted_in(env={"CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS": "50"})
        async with ClaudeSDKClient(options=options, transport=transport) as client:
            await client.query("hi")
            got = await collect(client)
            assert [m for m in got if m.startswith("result:")] == [
                "result:ASKED",
                "result:AFTER_ANSWER",
            ]

    anyio.run(_test)


def test_receive_frame_with_deadline_wakes_for_each_frame() -> None:
    async def _test() -> None:
        query = Query(transport=ScriptedCLI(), is_streaming_mode=True)
        got: list[Any] = []

        async def consume() -> None:
            got.append(await query.receive_frame(anyio.current_time() + 5))

        with anyio.fail_after(1):
            async with anyio.create_task_group() as tg:
                tg.start_soon(consume)
                await anyio.wait_all_tasks_blocked()
                await query._message_send.send(init())
        assert got == [init()]

    anyio.run(_test)


def test_receive_frame_with_deadline_ends_when_closed_while_parked() -> None:
    """Like a parked receive(), it reads disconnect() closing both ends as the end."""

    async def _test() -> None:
        query = Query(transport=ScriptedCLI(), is_streaming_mode=True)
        got: list[Any] = []

        async def consume() -> None:
            got.append(await query.receive_frame(anyio.current_time() + 5))

        with anyio.fail_after(1):
            async with anyio.create_task_group() as tg:
                tg.start_soon(consume)
                await anyio.wait_all_tasks_blocked()
                query._message_send.close()
                query.close_receive_stream()
        assert got == [None]

    anyio.run(_test)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, 600.0),
        ("1500", 1.5),
        ("0", None),
        ("-5", 600.0),
        ("soon", 600.0),
    ],
)
def test_run_end_ceiling_seconds(value: str | None, expected: float | None) -> None:
    env = {} if value is None else {"CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS": value}
    assert run_end_ceiling_seconds(env) == expected


@pytest.mark.parametrize(
    ("caller_env", "expected"),
    [
        ({}, "1"),
        ({"CLAUDE_CODE_SDK_READS_SESSION_STATE": "0"}, "0"),
    ],
)
def test_subprocess_transport_asks_for_session_state(
    caller_env: dict[str, str], expected: str
) -> None:
    from claude_agent_sdk._internal.transport.subprocess_cli import (
        SubprocessCLITransport,
    )

    captured: dict[str, str] = {}

    async def fake_open_process(*args: Any, **kwargs: Any) -> Any:
        captured.update(kwargs["env"])
        raise OSError("not spawning in tests")

    async def _test() -> None:
        transport = SubprocessCLITransport(
            prompt="hi",
            options=ClaudeAgentOptions(cli_path="/usr/bin/true", env=caller_env),
        )
        with (
            patch.dict("os.environ", {"CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK": "1"}),
            patch("anyio.open_process", fake_open_process),
            pytest.raises(Exception),  # noqa: B017 - only the env matters here
        ):
            await transport.connect()

    anyio.run(_test)
    assert captured["CLAUDE_CODE_SDK_READS_SESSION_STATE"] == expected
