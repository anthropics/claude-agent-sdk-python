"""Tests for what set_permission_mode() returns."""

import json
from typing import Any, get_args
from unittest.mock import AsyncMock, Mock

import pytest

from claude_agent_sdk import (
    ClaudeSDKClient,
    CLIConnectionError,
    PermissionMode,
    SDKControlSetPermissionModeResponse,
)
from claude_agent_sdk._internal.query import Query


async def _set_mode(frame: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Answer a request with a success frame; return the result and the request."""
    transport = AsyncMock()
    transport.is_ready = Mock(return_value=True)
    query = Query(transport=transport, is_streaming_mode=True)
    sent: dict[str, Any] = {}

    async def answer(line: str) -> None:
        control_request = json.loads(line)
        sent.update(control_request["request"])
        request_id = control_request["request_id"]
        query.pending_control_results[request_id] = {
            "subtype": "success",
            "request_id": request_id,
            **frame,
        }
        query.pending_control_responses[request_id].set()

    transport.write.side_effect = answer
    return await query.set_permission_mode("acceptEdits"), sent


@pytest.mark.anyio
class TestSetPermissionModeResult:
    async def test_sends_the_mode_requested(self) -> None:
        _, sent = await _set_mode({"response": {"mode": "plan"}})
        assert sent == {"subtype": "set_permission_mode", "mode": "acceptEdits"}

    @pytest.mark.parametrize("mode", get_args(PermissionMode))
    async def test_returns_the_mode_in_the_answer(self, mode: str) -> None:
        result, _ = await _set_mode({"response": {"mode": mode}})
        assert result == {"mode": mode}

    async def test_returns_default_for_its_alias(self) -> None:
        result, _ = await _set_mode({"response": {"mode": "manual"}})
        assert result == {"mode": "default"}

    async def test_returns_only_the_mode(self) -> None:
        result, _ = await _set_mode({"response": {"mode": "plan", "other": 1}})
        assert result == {"mode": "plan"}

    @pytest.mark.parametrize(
        "frame",
        [
            {},
            {"response": None},
            {"response": {}},
            {"response": {"mode": None}},
            {"response": {"mode": "nonsense"}},
            {"response": {"mode": ["plan"]}},
            {"response": {"mode": 1}},
        ],
    )
    async def test_none_without_a_known_mode(self, frame: dict[str, Any]) -> None:
        result, _ = await _set_mode(frame)
        assert result is None

    async def test_client_passes_the_result_on(self) -> None:
        client = ClaudeSDKClient()
        expected: SDKControlSetPermissionModeResponse = {"mode": "plan"}
        client._query = AsyncMock()
        client._query.set_permission_mode.return_value = expected
        assert await client.set_permission_mode("acceptEdits") == expected

    async def test_client_needs_a_connection(self) -> None:
        with pytest.raises(CLIConnectionError, match="Not connected"):
            await ClaudeSDKClient().set_permission_mode("plan")
