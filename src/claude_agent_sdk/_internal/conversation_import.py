"""Turn a conversation a host application owns into resumable session entries.

EXPERIMENTAL, and an interoperability experiment rather than a supported
interface. A :class:`~claude_agent_sdk.types.SessionStore` is documented as
holding opaque entries that Claude Code wrote itself. This module *writes* such
entries from a Messages API conversation (``[{"role": ..., "content": ...}]``)
so that Claude Code resumes a history it never produced. The entry shape is
Claude Code's on-disk transcript format, which is internal and may change in
any release: every caller needs a contract test against the Claude Code version
it ships with (see ``tests/test_single_inference_runtime.py``).

Only the minimal row shape is written: ``user`` and ``assistant`` rows chained
by ``parentUuid``. Claude Code's own bookkeeping rows are left
out; it resumes without them.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, cast

from .._cli_version import __cli_version__
from ..types import SessionKey, SessionStore, SessionStoreEntry
from .sessions import _validate_uuid, project_key_for_directory

__all__ = [
    "conversation_to_session_entries",
    "ends_with_tool_results_only",
    "import_conversation_to_store",
    "validate_conversation",
]

# Row uuids are derived from the session id and the row's position, so the same
# conversation always yields the same entries (a store that treats ``uuid`` as
# an idempotency key then tolerates a repeated import).
_ROW_NAMESPACE = uuid.UUID("6f1d3f0e-6c5b-4b56-9d0a-3d0f6f2f8a11")


def _blocks(index: int, content: Any) -> list[Mapping[str, Any]]:
    """Return the message's blocks, or raise for a shape Claude Code would repair."""
    if isinstance(content, str):
        if not content:
            raise ValueError(f"message {index} has empty content")
        return [{"type": "text", "text": content}]
    if not isinstance(content, Sequence) or not content:
        raise ValueError(
            f"message {index} content must be a string or a list of blocks"
        )
    for block in content:
        if not isinstance(block, Mapping) or not isinstance(block.get("type"), str):
            raise ValueError(f"message {index} has a content block without a type")
    return list(content)


def _rows(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Lay a validated conversation out as transcript rows Claude Code sends on as written.

    Claude Code joins consecutive user rows into one API message, and how the
    rows are cut decides whether it changes them on the way (observed on Claude
    Code 2.1.353, pinned by the contract tests):

    * tool results in a row of their own, then one row with all the text that
      follows them, arrive unchanged;
    * text spread over two rows gets a newline added to the first;
    * a last row that holds tool results *and* text gets a newline added to the
      text and a continuation line after it.

    So each user turn (the user messages between two assistant messages)
    becomes at most two rows: its tool results, then everything else.
    """
    rows: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    rest: list[Any] = []

    def close_turn() -> None:
        if results:
            rows.append({"role": "user", "content": list(results)})
        if len(rest) == 1 and isinstance(rest[0], str):
            rows.append({"role": "user", "content": rest[0]})
        elif rest:
            blocks = [
                {"type": "text", "text": b} if isinstance(b, str) else b for b in rest
            ]
            rows.append({"role": "user", "content": blocks})
        results.clear()
        rest.clear()

    for index, message in enumerate(messages):
        content = message["content"]
        if message["role"] == "assistant":
            close_turn()
            rows.append(
                {
                    "role": "assistant",
                    "content": [dict(b) for b in _blocks(index, content)],
                }
            )
        elif isinstance(content, str):
            rest.append(content)
        else:
            for block in content:
                (results if block["type"] == "tool_result" else rest).append(
                    dict(block)
                )
    close_turn()
    return rows


def ends_with_tool_results_only(messages: Sequence[Mapping[str, Any]]) -> bool:
    """Whether the last user turn holds tool results and nothing after them.

    Claude Code adds a line of text after such a turn when it continues it
    (``CLAUDE_CODE_RESUME_PROMPT``; it cannot be empty).
    """
    last = _rows(messages)[-1]["content"]
    return not isinstance(last, str) and all(
        b.get("type") == "tool_result" for b in last
    )


def validate_conversation(messages: Sequence[Mapping[str, Any]]) -> None:
    """Refuse a conversation that Claude Code would alter while resuming it.

    Claude Code repairs a transcript it considers broken: an unanswered tool
    call gets an invented "interrupted" result, and a transcript that ends with
    an assistant message waits for a prompt. Either would make the request the
    model receives differ from ``messages``, so those shapes are rejected here
    instead:

    * every message is ``user`` or ``assistant`` with non-empty content;
    * tool call ids are unique, and each call is answered by a ``tool_result``
      before the next assistant message and before the end;
    * a ``tool_result`` answers a call of the assistant message before it, and
      comes before any other content of its user turn (the API requires it);
    * the last message is a ``user`` message, which is what the model answers.
    """
    if not messages:
        raise ValueError("the conversation is empty")
    seen: set[str] = set()
    open_calls: set[str] = set()
    turn_has_other = False
    for index, message in enumerate(messages):
        role = message.get("role") if isinstance(message, Mapping) else None
        if role not in ("user", "assistant"):
            raise ValueError(f"message {index} has unsupported role {role!r}")
        blocks = _blocks(index, message.get("content"))
        if role == "assistant":
            turn_has_other = False
            if open_calls:
                raise ValueError(
                    f"tool call {sorted(open_calls)[0]!r} has no result before message {index}"
                )
            for block in blocks:
                if block["type"] == "tool_result":
                    raise ValueError(
                        f"message {index}: an assistant message holds a tool_result"
                    )
                if block["type"] != "tool_use":
                    continue
                call_id = block.get("id")
                if not isinstance(call_id, str) or not call_id:
                    raise ValueError(f"message {index}: a tool call has no id")
                if call_id in seen:
                    raise ValueError(
                        f"message {index}: tool call id {call_id!r} is used twice"
                    )
                if not isinstance(block.get("name"), str) or not block["name"]:
                    raise ValueError(
                        f"message {index}: tool call {call_id!r} has no name"
                    )
                if not isinstance(block.get("input"), Mapping):
                    raise ValueError(
                        f"message {index}: tool call {call_id!r} input is not an object"
                    )
                seen.add(call_id)
                open_calls.add(call_id)
            continue
        for block in blocks:
            if block["type"] == "tool_use":
                raise ValueError(f"message {index}: a user message holds a tool_use")
            if block["type"] != "tool_result":
                turn_has_other = True
                continue
            call_id = block.get("tool_use_id")
            if call_id not in open_calls:
                raise ValueError(
                    f"message {index}: tool_result {call_id!r} answers no pending tool call"
                )
            if turn_has_other:
                raise ValueError(
                    f"message {index}: a tool_result follows other content of its turn"
                )
            open_calls.discard(cast(str, call_id))
    if open_calls:
        raise ValueError(f"tool call {sorted(open_calls)[0]!r} has no result")
    if messages[-1]["role"] != "user":
        raise ValueError(
            "the conversation must end with a user message for the model to answer"
        )


def conversation_to_session_entries(
    messages: Sequence[Mapping[str, Any]],
    *,
    session_id: str,
    cwd: str,
    model: str = "claude",
    cli_version: str | None = None,
    now: datetime | None = None,
) -> list[SessionStoreEntry]:
    """Build the session entries that make Claude Code resume ``messages``.

    Args:
        messages: The conversation in Messages API form. Content blocks are
            copied through as given (text, images, ``tool_use`` with its id and
            input, ``tool_result``, thinking blocks with their signatures).
            The user messages between two assistant messages are one turn for
            the API; they are written as the turn's tool results and then the
            rest of its content, the layout Claude Code sends on unchanged.
        session_id: UUID of the session the entries belong to.
        cwd: Working directory the resuming process will run in.
        model: Model name recorded on assistant rows. It is not sent to the
            API; the resuming process's own ``model`` option is.
        cli_version: Claude Code version recorded on each row. Defaults to the
            version this SDK bundles.
        now: Timestamp of the last row; earlier rows are a millisecond apart
            before it. Defaults to the current time.

    Raises:
        ValueError: ``session_id`` is not a UUID, or :func:`validate_conversation`
            refuses the conversation.
    """
    if _validate_uuid(session_id) is None:
        raise ValueError(f"session_id must be a UUID, got {session_id!r}")
    validate_conversation(messages)
    end = now or datetime.now(timezone.utc)
    common = {
        "isSidechain": False,
        "userType": "external",
        "cwd": cwd,
        "sessionId": session_id,
        "version": cli_version or __cli_version__,
    }
    entries: list[SessionStoreEntry] = []
    parent: str | None = None
    rows = _rows(messages)
    for index, message in enumerate(rows):
        row_id = str(uuid.uuid5(_ROW_NAMESPACE, f"{session_id}/{index}"))
        stamp = end - timedelta(milliseconds=len(rows) - 1 - index)
        timestamp = stamp.astimezone(timezone.utc).isoformat(timespec="milliseconds")
        row: dict[str, Any] = {
            "parentUuid": parent,
            **common,
            "type": message["role"],
            "uuid": row_id,
            "timestamp": timestamp.replace("+00:00", "Z"),
        }
        content = message["content"]
        if message["role"] == "user":
            row["message"] = {"role": "user", "content": content}
        else:
            blocks = content
            calls = any(b["type"] == "tool_use" for b in blocks)
            row["message"] = {
                "id": "msg_imported_" + row_id.replace("-", "")[:24],
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": blocks,
                "stop_reason": "tool_use" if calls else "end_turn",
                "stop_sequence": None,
                # Zero on purpose: these rows were not billed through this runtime.
                "usage": {"input_tokens": 0, "output_tokens": 0},
            }
        entries.append(cast(SessionStoreEntry, row))
        parent = row_id
    return entries


async def import_conversation_to_store(
    messages: Sequence[Mapping[str, Any]],
    store: SessionStore,
    *,
    directory: str | None = None,
    session_id: str | None = None,
    model: str = "claude",
    cli_version: str | None = None,
) -> str:
    """Write ``messages`` into ``store`` as a session and return its id.

    The session is resumable with
    ``ClaudeAgentOptions(session_store=store, resume=<id>, cwd=directory)``.
    The counterpart of :func:`import_session_to_store`, which copies a session
    Claude Code wrote; this one writes a session Claude Code never ran.

    Args:
        messages: The conversation in Messages API form.
        store: Destination store. Use a new session id per import: entries are
            appended, never replaced.
        directory: Working directory of the resuming process (default: the
            current directory). It determines the store's ``project_key``.
        session_id: UUID to import under; a new one is made when omitted.
        model: See :func:`conversation_to_session_entries`.
        cli_version: See :func:`conversation_to_session_entries`.
    """
    sid = session_id or str(uuid.uuid4())
    # The same canonical path the resuming process reports as its cwd.
    cwd = os.path.realpath(directory or ".")
    entries = conversation_to_session_entries(
        messages, session_id=sid, cwd=cwd, model=model, cli_version=cli_version
    )
    key: SessionKey = {"project_key": project_key_for_directory(cwd), "session_id": sid}
    await store.append(key, entries)
    return sid
