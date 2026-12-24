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

Two more things a killed process can leave:

* a Claude Code that outlived it. It would go on with its one request and, when
  it keeps the session, append to the file after it was removed, which makes a
  new file nobody has a record of. So the record also says which process that
  Claude Code is (its id and when it started, which together name one process
  and no other), and an orphaned one is stopped before its file is removed:
  asked first, killed if it does not leave. One that cannot be stopped keeps
  its record, for a later attempt.
* half a session file. The file is written under another name
  (``<session>.jsonl.tmp``, which Claude Code does not list as a session) and
  given its own name when complete, so a session file is whole or absent; the
  unfinished one is removed with its record.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import signal
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any

__all__ = ["SessionRecord", "process_started", "remove_orphaned_sessions"]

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


def process_started(pid: int) -> str | None:
    """When the running process with this id started, as the system tells it;
    ``None`` when there is no such process, when it has ended and only waits
    for its parent to notice, or when the system cannot be asked (Windows).

    A process id is used again after its process ends; an id and a start time
    together are not, which is what lets a later process tell "the Claude Code
    this call started" from "some process that has its number now".
    """
    if os.name == "nt" or pid <= 0:
        return None
    try:
        out = subprocess.run(
            ["ps", "-o", "stat=,lstart=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=10,
            env={**os.environ, "LC_ALL": "C", "TZ": "UTC"},
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    state, _, started = out.stdout.strip().partition(" ")
    if not started or state.startswith("Z"):
        return None  # "Z": ended, and nothing of it runs any more
    return " ".join(started.split())


def _stop_orphan(pid: int, started: str, timeout: float) -> bool | None:
    """Stop the Claude Code a dead call left running. ``None`` when it is not
    running any more, ``True`` when it was and is now gone, ``False`` when it
    could not be stopped."""
    if process_started(pid) != started:
        return None  # gone, or its number belongs to another process now

    def gone(wait: float) -> bool:
        deadline = time.monotonic() + wait
        while process_started(pid) == started:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
        return True

    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.kill(pid, signal.SIGTERM)
    if gone(timeout):
        return True
    # Still the same process: the start time was just read again.
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    return gone(2.0)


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

    def runtime(self, pid: int) -> None:
        """Note which process is the Claude Code of this call, beside the
        record: a file of its own, written whole, so the record itself is never
        half rewritten. Not being able to note it only loses the extra check."""
        started = process_started(pid)
        if self._file is None or started is None:
            return
        unfinished_note, side = _notes(self.path)
        with contextlib.suppress(OSError):
            descriptor = os.open(
                unfinished_note, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600
            )
            with os.fdopen(descriptor, "w", encoding="utf-8") as file:
                json.dump({"pid": pid, "started": started}, file)
            unfinished_note.replace(side)

    def close(self) -> None:
        """Drop the record: the session file it names has been removed."""
        file, self._file = self._file, None
        if file is None:
            return
        # Unlinked before the lock goes, so no one finds it unlocked.
        for path in (*_notes(self.path), self.path):
            with contextlib.suppress(OSError):
                path.unlink()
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


def _notes(record: Path) -> tuple[Path, Path]:
    """The note of a record's Claude Code, and that note while it is written."""
    side = record.with_suffix(".runtime")
    return side.with_name(side.name + ".tmp"), side


def _orphaned_runtime(item: Path) -> tuple[int, str] | None:
    """The Claude Code process a record's call noted, when it noted one."""
    try:
        noted = json.loads(_notes(item)[1].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(noted, dict):
        return None
    pid, started = noted.get("pid"), noted.get("started")
    if isinstance(pid, int) and not isinstance(pid, bool) and isinstance(started, str):
        return pid, started
    return None


def remove_orphaned_sessions(
    records: str | os.PathLike[str],
    stop_timeout: float = 2.0,
) -> list[dict[str, Any]]:
    """Remove the session files of calls whose process is gone.

    ``records`` is the folder given to ``single_inference(session_records=...)``.
    A record that a running call holds is skipped. For every other record, a
    Claude Code that the call left running is stopped first (``stop_timeout``
    seconds to leave by itself, then killed). Then the session file is removed
    when it is still the file that was written (see the module documentation),
    and kept otherwise; the record is dropped either way. Only a Claude Code
    that cannot be stopped keeps both, for a later call of this function.

    Returns one entry per record that was not in use: ``{"session": <path>,
    "removed": <bool>, "why": <text>}``, with ``"stopped": <pid>`` when a
    Claude Code had to be stopped. It does not raise for a record or a file it
    cannot handle.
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
            stopped: dict[str, Any] = {}
            left = _orphaned_runtime(item) if described is not None else None
            if left is not None:
                outcome = _stop_orphan(*left, stop_timeout)
                if outcome is False:
                    # It may still write to the file. Everything stays as it
                    # is, the record included, until it can be stopped.
                    done.append(
                        {
                            "session": str(described[0]) if described else None,
                            "removed": False,
                            "why": "its Claude Code is still running",
                        }
                    )
                    continue
                if outcome:
                    stopped = {"stopped": left[0]}
            if described is None:
                # Written by a call that died before it created anything, or
                # not by this SDK at all: nothing to remove but the record.
                entry = {"session": None, "removed": False, "why": "no usable record"}
            else:
                path, size, digest, made_folder = described
                entry = {"session": str(path), **_remove(path, size, digest), **stopped}
                if made_folder and not path.exists():
                    # Only when empty: anything else in it is not this call's.
                    with contextlib.suppress(OSError):
                        path.parent.rmdir()
            for gone in (*_notes(item), item):
                with contextlib.suppress(OSError):
                    gone.unlink()
            done.append(entry)
    return done


def unfinished(path: Path) -> Path:
    """Where a session file is written before it has its own name."""
    return path.with_name(path.name + ".tmp")


def _remove(path: Path, size: int, digest: str) -> dict[str, Any]:
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        # The call may have ended while it wrote the file: that one is this
        # call's by its name (the session's own id), and nobody reads it.
        try:
            unfinished(path).unlink()
        except OSError:
            return {"removed": False, "why": "it was already gone"}
        return {"removed": True, "why": "its call ended while writing it"}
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
