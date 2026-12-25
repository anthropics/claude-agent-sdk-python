"""Tests for the errors a failed control request raises."""

import copy
import json
import pickle
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, Mock

import anyio
import pytest

from claude_agent_sdk import (
    ClaudeSDKError,
    ControlRequestError,
    ControlRequestTimeoutError,
)
from claude_agent_sdk._internal.query import Query


def _make_query(answer: dict[str, Any] | None) -> Query:
    """A streaming Query whose CLI answers each control request with ``answer``.

    The answer goes through the real read loop as a ``control_response``
    frame. With ``answer=None`` the CLI never answers.
    """
    send, receive = anyio.create_memory_object_stream[dict[str, Any]](10)
    transport = AsyncMock()
    transport.is_ready = Mock(return_value=True)

    async def write(line: str) -> None:
        frame = json.loads(line)
        if frame.get("type") == "control_request" and answer is not None:
            await send.send(
                {
                    "type": "control_response",
                    "response": {"request_id": frame["request_id"], **answer},
                }
            )

    async def read_messages() -> AsyncIterator[dict[str, Any]]:
        async with receive:
            async for frame in receive:
                yield frame

    transport.write = AsyncMock(side_effect=write)
    transport.read_messages = read_messages
    return Query(transport=transport, is_streaming_mode=True)


@pytest.mark.anyio
class TestControlRequestErrors:
    async def test_error_response_raises_control_request_error(self) -> None:
        q = _make_query({"subtype": "error", "error": "server not found"})
        await q.start()
        try:
            with pytest.raises(ControlRequestError) as exc_info:
                await q.toggle_mcp_server("srv", True)
        finally:
            await q.close()

        err = exc_info.value
        assert isinstance(err, ClaudeSDKError)
        assert not isinstance(err, ControlRequestTimeoutError)
        # The CLI's text is the message, as before.
        assert str(err) == "server not found"
        assert err.request_subtype == "mcp_toggle"

    @pytest.mark.parametrize(
        "answer", [{"subtype": "error"}, {"subtype": "error", "error": None}]
    )
    async def test_error_response_without_text(self, answer: dict[str, Any]) -> None:
        q = _make_query(answer)
        await q.start()
        try:
            with pytest.raises(ControlRequestError, match="^Unknown error$") as exc:
                await q.set_model("haiku")
        finally:
            await q.close()
        assert exc.value.request_subtype == "set_model"

    async def test_success_response_still_returns(self) -> None:
        q = _make_query({"subtype": "success", "response": {"mode": "plan"}})
        await q.start()
        try:
            assert await q.set_permission_mode("plan") == {"mode": "plan"}
        finally:
            await q.close()

    async def test_timeout_raises_control_request_timeout_error(self) -> None:
        q = _make_query(None)
        await q.start()
        try:
            with pytest.raises(ControlRequestTimeoutError) as exc_info:
                await q._send_control_request({"subtype": "interrupt"}, timeout=0.05)
        finally:
            await q.close()

        err = exc_info.value
        assert isinstance(err, ControlRequestError)
        assert isinstance(err, ClaudeSDKError)
        assert str(err) == "Control request timeout: interrupt"
        assert err.request_subtype == "interrupt"
        assert isinstance(err.__cause__, TimeoutError)
        assert q.pending_control_responses == {}
        assert q.pending_control_results == {}


class TestControlRequestErrorCopies:
    @pytest.mark.parametrize("cls", [ControlRequestError, ControlRequestTimeoutError])
    def test_survives_pickle_and_copy(self, cls: type[ControlRequestError]) -> None:
        err = cls("server not found", request_subtype="mcp_toggle")
        for clone in (pickle.loads(pickle.dumps(err)), copy.copy(err)):
            assert type(clone) is cls
            assert str(clone) == "server not found"
            assert clone.request_subtype == "mcp_toggle"
