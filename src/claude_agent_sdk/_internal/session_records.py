"""A record of each session file :func:`single_inference` writes, for crash recovery.

``single_inference(session_on_disk=True)`` puts the host's conversation in
Claude Code's own projects directory for the length of a call and removes it
when the call ends. A process that is killed outright removes nothing, and the
file would stay among the person's own sessions.

With ``session_records=<folder>`` the call first writes a small record there:
where the session file will be, and the size and digest of what is written to
it. The record is locked for as long as the call runs. A later
:func:`remove_orphaned_sessions` finds the records nobody holds any more and
removes the session files they name, and only those:

* the record must be unlocked, which the operating system guarantees once the
  process that wrote it is gone (a process id can be reused; a lock cannot);
* the file must still begin with exactly the bytes that were written;
* nothing after those bytes may be a turn someone added. Claude Code appends
  bookkeeping rows of its own during a call, and a person who resumed the
  session in Claude Code appends a ``user`` row first: such a file is theirs
  now and is left alone.

A file that fails a check is kept and its record dropped, so it is never
looked at again. Nothing here reads a credential, and no session file is ever
changed: it is removed whole or not touched.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any

__all__ = ["SessionRecord", "remove_orphaned_sessions"]

_VERSION = 1


def _lock(file: IO[Any]) -> bool:
    """Take the record's lock without waiting; ``False`` when another holder has it."""
    try:
        if os.name == "nt":
            import msvcrt

            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
        else:
            import fcntl

            fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


class SessionRecord:
    """The record of one session file, held (and locked) while the call runs."""

    def __init__(
        self,
        folder: str | os.PathLike[str],
        session_file: Path,
        made_folder: bool,
        content: bytes,
    ) -> None:
        records = Path(folder)
        records.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = records / f"{session_file.stem}.json"
        descriptor = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        self._file: IO[Any] | None = os.fdopen(descriptor, "r+", encoding="utf-8")
        try:
            if not _lock(self._file):
                raise OSError(f"could not lock the session record {self.path}")
            json.dump(
                {
                    "version": _VERSION,
                    "session": str(session_file),
                    "made_folder": made_folder,
                    "size": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "pid": os.getpid(),
                    "created": datetime.now(timezone.utc).isoformat(),
                },
                self._file,
            )
            self._file.flush()
            # On disk before the session file exists: a crash between the two
            # leaves a record of a file that is not there, never the reverse.
            os.fsync(self._file.fileno())
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Drop the record: the session file it names has been removed."""
        file, self._file = self._file, None
        if file is None:
            return
        # Unlinked before the lock goes, so no one finds it unlocked.
        with contextlib.suppress(OSError):
            self.path.unlink()
        with contextlib.suppress(OSError):
            file.close()


def _kept(data: bytes, size: int, digest: str) -> str | None:
    """Why this file is not (or no longer) the one the record describes."""
    if len(data) < size or hashlib.sha256(data[:size]).hexdigest() != digest:
        return "it does not begin with what was written"
    lines = data[size:].split(b"\n")
    # A Claude Code that was stopped can leave half a row at the very end.
    whole, last = lines[:-1], lines[-1]
    for number, line in enumerate([*whole, last]):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            if number == len(whole):
                continue
            return "a row after the written ones cannot be read"
        if not isinstance(row, dict):
            return "a row after the written ones cannot be read"
        if row.get("type") == "user":
            return "a turn was added to it after it was written"
    return None


def _described(record: Any, name: str) -> tuple[Path, int, str, bool] | None:
    """The record's fields when they describe a session file this SDK could have written."""
    if not isinstance(record, dict) or record.get("version") != _VERSION:
        return None
    session, size, digest = (
        record.get("session"),
        record.get("size"),
        record.get("sha256"),
    )
    if not (
        isinstance(session, str) and isinstance(size, int) and isinstance(digest, str)
    ):
        return None
    path = Path(session)
    try:
        uuid.UUID(path.stem)
    except ValueError:
        return None
    if not (
        path.is_absolute()
        and path.suffix == ".jsonl"
        and path.stem == name
        and path.parent.parent.name == "projects"
    ):
        return None
    return path, size, digest, record.get("made_folder") is True


def remove_orphaned_sessions(
    records: str | os.PathLike[str],
) -> list[dict[str, Any]]:
    """Remove the session files of calls whose process is gone.

    ``records`` is the folder given to ``single_inference(session_records=...)``.
    A record that a running call holds is skipped. For every other record the
    session file is removed when it is still the file that was written (see the
    module documentation), and kept otherwise; the record is dropped either way.

    Returns one entry per record that was not in use: ``{"session": <path>,
    "removed": <bool>, "why": <text>}``. It does not raise for a record or a
    file it cannot handle.
    """
    done: list[dict[str, Any]] = []
    try:
        found = sorted(Path(records).glob("*.json"))
    except OSError:
        return done
    for item in found:
        try:
            file = item.open("r+", encoding="utf-8")
        except OSError:
            continue
        with file:
            if not _lock(file):
                continue  # a call is running
            try:
                record = json.loads(file.read() or "null")
            except ValueError:
                record = None
            described = _described(record, item.stem)
            if described is None:
                # Written by a call that died before it created anything, or
                # not by this SDK at all: nothing to remove but the record.
                entry = {"session": None, "removed": False, "why": "no usable record"}
            else:
                path, size, digest, made_folder = described
                entry = {"session": str(path), **_remove(path, size, digest)}
                if made_folder and not path.exists():
                    # Only when empty: anything else in it is not this call's.
                    with contextlib.suppress(OSError):
                        path.parent.rmdir()
            with contextlib.suppress(OSError):
                item.unlink()
            done.append(entry)
    return done


def _remove(path: Path, size: int, digest: str) -> dict[str, Any]:
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return {"removed": False, "why": "it was already gone"}
    except OSError as exc:
        return {"removed": False, "why": f"it could not be read ({type(exc).__name__})"}
    why = _kept(data, size, digest)
    if why is not None:
        return {"removed": False, "why": why}
    try:
        path.unlink()
    except OSError as exc:
        return {
            "removed": False,
            "why": f"it could not be removed ({type(exc).__name__})",
        }
    return {"removed": True, "why": "its call ended without removing it"}
