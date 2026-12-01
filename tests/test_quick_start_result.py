"""Exercise the quickstart's result reporting with an offline message stream."""

import runpy
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

import claude_agent_sdk
from claude_agent_sdk import ResultMessage


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("is_error", "expected_line"),
    [(True, "Done: error"), (False, "Done: success")],
)
async def test_basic_example_reports_result(
    is_error: bool,
    expected_line: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def fake_query(*, prompt: str) -> AsyncIterator[ResultMessage]:
        yield ResultMessage(
            subtype="success",
            duration_ms=1,
            duration_api_ms=1,
            is_error=is_error,
            num_turns=1,
            session_id="test-session",
        )

    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)
    example_path = Path(__file__).resolve().parents[1] / "examples" / "quick_start.py"
    example = runpy.run_path(str(example_path))
    await example["basic_example"]()

    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if line.startswith("Done:")] == [expected_line]
