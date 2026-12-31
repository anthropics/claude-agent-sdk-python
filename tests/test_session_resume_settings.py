"""Tests for resuming from a SessionStore while user settings are being saved."""

from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import pytest

from claude_agent_sdk import ClaudeAgentOptions, InMemorySessionStore
from claude_agent_sdk._internal import session_resume
from claude_agent_sdk._internal.session_store import project_key_for_directory

pytestmark = pytest.mark.anyio

SESSION_ID = "550e8400-e29b-41d4-a716-446655440000"
SAVED = b'{"language": "French", "theme": "dark"}'
HALF_SAVED = [
    pytest.param(b"", id="empty"),
    pytest.param(SAVED[:-4], id="cut-short"),
    pytest.param('{"language": "Français"}'.encode()[:19], id="cut-in-a-character"),
    pytest.param(SAVED + b'ized"}', id="leftover-tail"),
]


@pytest.fixture(autouse=True)
def no_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(session_resume, "_SETTINGS_READ_INTERVAL_S", 0)
    # So that a slow machine can't make a half-saved file look old.
    monkeypatch.setattr(session_resume, "_SETTINGS_SAVE_PAUSE_S", 60)


@pytest.fixture(autouse=True)
def temp_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "tmp"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    return root


@pytest.fixture
def settings(tmp_path: Path) -> Path:
    return tmp_path / "settings.json"


async def resume(settings: Path, after_read: Callable[[int], object]) -> bytes | None:
    """Resume a session and return its copy of ``settings``.

    ``after_read(n)`` runs right after the nth read of that file. Each attempt
    to copy it reads it twice.
    """
    store = InMemorySessionStore()
    await store.append(
        {"project_key": project_key_for_directory(), "session_id": SESSION_ID},
        [{"type": "user", "uuid": "u1"}],
    )
    real_read = session_resume._read_if_present
    reads = 0

    def observed_read(src: Path) -> bytes | None:
        nonlocal reads
        content = real_read(src)
        if src == settings:
            reads += 1
            after_read(reads)
        return content

    with patch.object(session_resume, "_read_if_present", observed_read):
        m = await session_resume.materialize_resume_session(
            ClaudeAgentOptions(
                session_store=store,
                resume=SESSION_ID,
                env={"CLAUDE_CONFIG_DIR": str(settings.parent)},
            )
        )
    assert m is not None
    try:
        copy = m.config_dir / settings.name
        return copy.read_bytes() if copy.exists() else None
    finally:
        await m.cleanup()


@pytest.mark.parametrize(
    "half_saved",
    [*HALF_SAVED, pytest.param(SAVED.replace(b"theme", b"thme"), id="valid-json")],
)
async def test_copies_the_finished_save(settings: Path, half_saved: bytes) -> None:
    settings.write_bytes(half_saved)
    assert await resume(settings, lambda _: settings.write_bytes(SAVED)) == SAVED


@pytest.mark.parametrize("half_saved", HALF_SAVED)
async def test_waits_for_a_paused_save(settings: Path, half_saved: bytes) -> None:
    def finish_save(n: int) -> None:
        if n == 60:
            settings.write_bytes(SAVED)

    settings.write_bytes(half_saved)
    assert await resume(settings, finish_save) == SAVED


async def test_waits_for_a_save_that_replaces_the_file(settings: Path) -> None:
    def save(n: int) -> None:
        if n == 2:
            settings.unlink()
        elif n == 5:
            settings.write_bytes(SAVED)

    settings.write_bytes(SAVED[:-4])
    assert await resume(settings, save) == SAVED


async def test_waits_for_a_save_that_removed_the_file(
    settings: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def finish_save(n: int) -> None:
        if n == 1:
            settings.write_bytes(SAVED)

    monkeypatch.setattr(time, "time", lambda: settings.parent.stat().st_mtime)
    assert await resume(settings, finish_save) == SAVED


@pytest.mark.parametrize(
    ("name", "folder_age", "looks"),
    [
        pytest.param("settings.json", 0, 4, id="folder-keeps-changing"),
        pytest.param("settings.json", 1, 1, id="folder-unchanged"),
        pytest.param("cowork_settings.json", 0, 1, id="cowork"),
    ],
)
async def test_missing_file_is_skipped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    folder_age: int,
    looks: int,
) -> None:
    reads: list[int] = []
    monkeypatch.setattr(time, "time", lambda: tmp_path.stat().st_mtime + folder_age)
    assert await resume(tmp_path / name, reads.append) is None
    assert len(reads) == looks


async def test_waits_a_little_if_a_half_saved_file_looks_old(settings: Path) -> None:
    def finish_save(n: int) -> None:
        if n == 6:
            settings.write_bytes(SAVED)

    settings.write_bytes(SAVED[:-4])
    os.utime(settings, (1, 1))
    assert await resume(settings, finish_save) == SAVED


async def test_old_text_that_is_not_json_is_copied(settings: Path) -> None:
    settings.write_bytes(SAVED[:-4])
    os.utime(settings, (1, 1))
    assert await resume(settings, lambda _: None) == SAVED[:-4]


@pytest.mark.parametrize(
    "save",
    [
        pytest.param(lambda path, n: path.write_text(f'{{"n": {n}}}'), id="changing"),
        pytest.param(lambda path, n: path.write_bytes(SAVED[:-4]), id="never-json"),
        pytest.param(lambda path, n: path.write_bytes(b""), id="always-empty"),
    ],
)
async def test_raises_if_the_file_keeps_changing(
    settings: Path, temp_root: Path, save: Callable[[Path, int], object]
) -> None:
    save(settings, 0)
    with pytest.raises(RuntimeError, match="kept changing"):
        await resume(settings, lambda n: save(settings, n))
    assert list(temp_root.iterdir()) == []


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "latin-1"])
async def test_json_is_copied_at_once(settings: Path, encoding: str) -> None:
    reads: list[int] = []
    text = '{"language": "Français"}'.encode(encoding)
    settings.write_bytes(text)
    assert await resume(settings, reads.append) == text
    assert reads == [1, 2]


async def test_empty_read_only_file_is_copied_at_once(settings: Path) -> None:
    reads: list[int] = []
    settings.touch()
    settings.chmod(0o444)
    assert await resume(settings, reads.append) == b""
    assert reads == [1, 2]


async def test_empty_file_that_is_removed_is_skipped(settings: Path) -> None:
    def remove(n: int) -> None:
        if n == 4:
            settings.unlink()

    settings.touch()
    assert await resume(settings, remove) is None
