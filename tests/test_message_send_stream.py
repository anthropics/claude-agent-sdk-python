"""Tests for the send side of ``Query``'s message stream."""

import copy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from claude_agent_sdk._internal.query import Query, _NotifyingSendStream


@pytest.mark.anyio
@pytest.mark.parametrize("read_until_idle", [False, True])
async def test_statistics_are_the_streams(read_until_idle: bool) -> None:
    # With can_use_tool the stream holds 100 messages.
    query = Query(
        transport=MagicMock(),
        is_streaming_mode=True,
        can_use_tool=AsyncMock(),
        read_until_idle=read_until_idle,
    )
    try:
        query._message_send.send_nowait({"type": "system"})
        statistics = query._message_send.statistics()
        assert (statistics.current_buffer_used, statistics.max_buffer_size) == (1, 100)
    finally:
        query._message_send.close()
        query._message_receive.close()


def test_a_name_the_wrapper_does_not_define_is_looked_up_on_the_stream() -> None:
    stream = SimpleNamespace(marker=object())
    wrapper = _NotifyingSendStream(stream, lambda: None)  # type: ignore[arg-type]
    assert wrapper.marker is stream.marker
    assert not hasattr(wrapper, "no_such_attribute")


def test_the_wrapper_can_be_copied() -> None:
    stream = SimpleNamespace(marker=object())
    wrapper = _NotifyingSendStream(stream, lambda: None)  # type: ignore[arg-type]
    assert copy.copy(wrapper).marker is stream.marker
    assert not hasattr(_NotifyingSendStream.__new__(_NotifyingSendStream), "marker")
