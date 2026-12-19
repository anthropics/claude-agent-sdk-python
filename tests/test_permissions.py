"""Tests for the checks around ``can_use_tool`` in ``_internal/permissions.py``."""

from typing import Any

import anyio
import pytest

from claude_agent_sdk import ClaudeAgentOptions, PermissionResultAllow
from claude_agent_sdk._internal.permissions import (
    answer_permission_request,
    configure_can_use_tool,
)
from claude_agent_sdk.types import SDKControlPermissionRequest

REQUEST: SDKControlPermissionRequest = {
    "subtype": "can_use_tool",
    "tool_name": "Bash",
    "input": {"command": "ls"},
    "permission_suggestions": None,
    "blocked_path": None,
    "tool_use_id": "toolu_1",
}


async def _allow(*_args: Any) -> PermissionResultAllow:
    return PermissionResultAllow()


def test_callback_and_prompt_tool_cannot_be_combined():
    options = ClaudeAgentOptions(
        can_use_tool=_allow, permission_prompt_tool_name="mcp__x__y"
    )
    with pytest.raises(ValueError, match="permission_prompt_tool_name"):
        configure_can_use_tool(options)


def test_callback_routes_prompts_over_stdio():
    options = configure_can_use_tool(ClaudeAgentOptions(can_use_tool=_allow))
    assert options.permission_prompt_tool_name == "stdio"


def test_request_without_a_callback_is_refused():
    with pytest.raises(Exception, match="callback is not provided"):
        anyio.run(answer_permission_request, None, REQUEST)


def test_callback_must_return_a_permission_result():
    async def returns_true(*_args: Any) -> Any:
        return True

    with pytest.raises(TypeError, match="must return PermissionResult"):
        anyio.run(answer_permission_request, returns_true, REQUEST)
