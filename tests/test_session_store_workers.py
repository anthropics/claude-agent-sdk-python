"""Regression tests for store-backed session listing."""

from typing import cast

import anyio
import pytest

from claude_agent_sdk._internal import sessions
from claude_agent_sdk.types import (
    SessionKey,
    SessionStore,
    SessionStoreEntry,
    SessionStoreListEntry,
)


@pytest.mark.anyio
async def test_listing_reuses_load_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sessions, "_STORE_LIST_LOAD_CONCURRENCY", 2)
    workers: set[int] = set()
    loaded: list[str] = []

    class Store(SessionStore):
        async def append(
            self, key: SessionKey, entries: list[SessionStoreEntry]
        ) -> None:
            raise NotImplementedError

        async def list_sessions(self, project_key: str) -> list[SessionStoreListEntry]:
            return [{"session_id": str(i), "mtime": i} for i in range(9)]

        async def load(self, key: SessionKey) -> list[SessionStoreEntry] | None:
            workers.add(anyio.get_current_task().id)
            loaded.append(key["session_id"])
            await anyio.sleep(0)
            # Both workers must survive an initial failed load.
            if key["session_id"] in {"0", "1"}:
                raise OSError("unavailable")
            if key["session_id"] == "2":
                return None
            title = {"type": "custom-title", "customTitle": key["session_id"]}
            return [cast(SessionStoreEntry, title)]

    infos = await sessions.list_sessions_from_store(Store())

    assert len(workers) == 2
    assert sorted(loaded) == [str(i) for i in range(9)]
    assert [info.session_id for info in infos] == [
        "8",
        "7",
        "6",
        "5",
        "4",
        "3",
        "1",
        "0",
    ]
    assert [info.summary for info in infos] == ["8", "7", "6", "5", "4", "3", "", ""]


@pytest.mark.anyio
async def test_listing_stops_loading_when_cancelled() -> None:
    total = 1_000
    loads = 0

    class Store(SessionStore):
        async def append(
            self, key: SessionKey, entries: list[SessionStoreEntry]
        ) -> None:
            raise NotImplementedError

        async def list_sessions(self, project_key: str) -> list[SessionStoreListEntry]:
            return [{"session_id": str(i), "mtime": i} for i in range(total)]

        async def load(self, key: SessionKey) -> list[SessionStoreEntry] | None:
            # Never awaits, so only the worker's checkpoint can observe the cancel.
            nonlocal loads
            loads += 1
            if loads == 20:
                scope.cancel()
            return None

    with anyio.CancelScope() as scope:
        await sessions.list_sessions_from_store(Store())

    assert scope.cancelled_caught
    # The exact count depends on the scheduler.
    assert 20 <= loads < total // 2
