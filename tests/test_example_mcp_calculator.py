"""Offline tests for the calculator example's message rendering."""

import runpy
from pathlib import Path
from typing import Any

import pytest

import claude_agent_sdk
from claude_agent_sdk._internal.message_parser import parse_message

_EXAMPLE_PATH = Path(__file__).parent.parent / "examples" / "mcp_calculator.py"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("Calculate √144", "User: Calculate √144\n"),
        ("", "User: \n"),
        ([{"type": "text", "text": "Calculate 12 + 30"}], "User: Calculate 12 + 30\n"),
        (
            [
                {"type": "text", "text": "Check this result"},
                {"type": "tool_result", "tool_use_id": "t1", "content": "42"},
            ],
            "User: Check this result\nTool Result: 42...\n",
        ),
    ],
)
def test_display_user_message(
    content: str | list[dict[str, Any]],
    expected: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    display_message = runpy.run_path(str(_EXAMPLE_PATH))["display_message"]
    message = parse_message({"type": "user", "message": {"content": content}})
    assert isinstance(message, claude_agent_sdk.UserMessage)
    display_message(message)
    assert capsys.readouterr().out == expected


def test_calculator_example_entry_point(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class FakeClient:
        """Replay local SDK messages without starting the CLI or making API calls."""

        def __init__(self, *, options: claude_agent_sdk.ClaudeAgentOptions):
            self.options = options

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            pass

        async def query(self, _prompt):
            pass

        async def receive_response(self):
            yield parse_message(
                {"type": "user", "message": {"content": "A replayed user message"}}
            )
            yield claude_agent_sdk.ResultMessage(
                subtype="success",
                duration_ms=0,
                duration_api_ms=0,
                is_error=False,
                num_turns=1,
                session_id="offline-test",
            )

    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", FakeClient)
    runpy.run_path(str(_EXAMPLE_PATH), run_name="__main__")
    output = capsys.readouterr().out
    assert output.count("Prompt: ") == 6
    assert output.count("User: A replayed user message\n") == 6
    assert output.count("Result ended\n") == 6
