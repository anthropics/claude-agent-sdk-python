"""Local verification at the same delivery boundary for both public clients."""

import json
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import AsyncMock, patch

import pytest

from claude_agent_sdk import (
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ResultMessage,
    ThrongCheck,
    ThrongCheckResult,
    query,
)
from claude_agent_sdk._internal.message_parser import parse_live_message, parse_message
from tests.test_receive_response_background import BG_ORIGIN, ScriptedCLI, result

pytestmark = pytest.mark.anyio


@pytest.fixture
def options(tmp_path: Path) -> ClaudeAgentOptions:
    repo = tmp_path / "working tree"
    repo.mkdir()
    executable = tmp_path / "throng.exe"
    executable.touch()
    return ClaudeAgentOptions(cwd=repo, throng_check=ThrongCheck(executable))


@pytest.fixture
def run():
    with patch("claude_agent_sdk._internal.throng_check.anyio.run_process") as mock:
        yield mock


VERSION = CompletedProcess([], 0, b"throng 0.6.0\n")
UNIT = {"ok": True, "exit_code": 0, "cached": True, "passed": 4, "failed": 0}
PASS = {"ok": True, "outcome": "hit", "units": [UNIT], "gates": []}


def response(code, report):
    return CompletedProcess([], code, json.dumps(report).encode())


@pytest.mark.parametrize("mode", ["single", "interactive", "idle"])
async def test_clients_check_the_host_checkout_once(options, run, mode):
    frame = result("done") | {"terminal_reason": "completed"}
    transport = ScriptedCLI([frame])
    run.side_effect = [VERSION, response(0, PASS)]
    if mode == "single":
        transport.end_input = AsyncMock(side_effect=transport.finish)
        messages = [
            m async for m in query(prompt="fix", options=options, transport=transport)
        ]
    else:
        options.wait_for_background_agents = mode == "idle"
        async with ClaudeSDKClient(options, transport=transport) as client:
            await client.query("fix")
            messages = [m async for m in client.receive_response()]
    [message] = messages
    assert isinstance(message, ResultMessage)
    assert message.throng_check == ThrongCheckResult("passed", 1, 1, 4, 0)
    assert not message.is_error and message.result == "done"
    executable = str(options.throng_check.executable.resolve())
    assert [call.args[0] for call in run.await_args_list] == [
        [executable, "--version"],
        [executable, "check", "--repo", str(options.cwd.resolve()), "--json"],
    ]


@pytest.mark.parametrize(
    ("check", "expected"),
    [
        (
            response(
                2,
                PASS
                | {
                    "ok": False,
                    "units": [
                        UNIT | {"ok": False, "failed": 1, "output_tail": "private"}
                    ],
                },
            ),
            "failed",
        ),
        (response(2, {"ok": False, "unavailable": "pytest"}), "unavailable"),
        (response(3, {"ok": False, "outcome": "unchecked", "ran": False}), "unchecked"),
        (response(0, PASS | {"units": []}), "invalid"),
        (response(0, PASS | {"units": [UNIT | {"failed": 1}]}), "invalid"),
        (response(0, PASS | {"gates": [{"ok": False}]}), "invalid"),
        (response(2, PASS), "invalid"),
        (CompletedProcess([], 0, b"private"), "invalid"),
        (TimeoutError(), "timeout"),
        (FileNotFoundError(), "unavailable"),
    ],
)
async def test_unproven_success_is_an_error(options, run, check, expected):
    run.side_effect = [VERSION, check]
    message = await parse_live_message(result("done"), options)
    assert message.is_error and message.throng_check.status == expected
    assert message.result == "done" and message.subtype == "success"
    assert expected in message.errors[-1]
    assert "private" not in repr(message)


async def test_does_not_trust_wire_proof_or_run_on_noncompletions(options, run):
    frame = result("done") | {"throng_check": {"status": "passed"}}
    assert parse_message(frame).throng_check is None
    assert (await parse_live_message(frame, ClaudeAgentOptions())).throng_check is None
    for extra in [
        {"is_error": True},
        {"subtype": "error_max_turns"},
        {"terminal_reason": "aborted_tools"},
        {"origin": BG_ORIGIN},
        {"deferred_tool_use": {"id": "id", "name": "Bash", "input": {}}},
    ]:
        assert (await parse_live_message(frame | extra, options)).throng_check is None
    run.assert_not_awaited()


async def test_unsafe_configuration_and_wrong_version(options, run):
    frame = result("done")
    for path in (Path("throng"), options.cwd / "throng.exe"):
        if path.is_absolute():
            path.touch()
        bad = ClaudeAgentOptions(cwd=options.cwd, throng_check=ThrongCheck(path))
        assert (await parse_live_message(frame, bad)).is_error
    run.assert_not_awaited()
    run.return_value = CompletedProcess([], 0, b"throng 0.5.20")
    assert (await parse_live_message(frame, options)).is_error
    run.assert_awaited_once()
