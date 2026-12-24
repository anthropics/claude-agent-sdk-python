"""Regression test for result status reporting in the max_budget_usd example."""

import importlib.util
from dataclasses import replace
from pathlib import Path

from claude_agent_sdk import ResultMessage

_EXAMPLE_PATH = Path(__file__).parents[1] / "examples" / "max_budget_usd.py"
_spec = importlib.util.spec_from_file_location("_max_budget_usd_example", _EXAMPLE_PATH)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


def test_format_status_checks_is_error_with_success_subtype() -> None:
    message = ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=True,
        num_turns=1,
        session_id="s",
    )
    status = _module.format_status(message)
    assert "error" in status
    assert status != "success"
    assert _module.format_status(replace(message, is_error=False)) == "success"
