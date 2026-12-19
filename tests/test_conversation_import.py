"""Tests for writing a host-owned conversation as resumable session entries."""

import json
from datetime import datetime, timezone

import anyio
import pytest

from claude_agent_sdk import (
    InMemorySessionStore,
    conversation_to_session_entries,
    import_conversation_to_store,
    project_key_for_directory,
    validate_conversation,
)
from claude_agent_sdk._cli_version import __cli_version__
from claude_agent_sdk._internal.conversation_import import (
    ANNOUNCEMENT_TYPES,
    announcement_rows,
    conversation_digest,
    ends_with_tool_results_only,
    splice_announcements,
)

SID = "0b0f3f6e-3c3b-4d0e-9c53-0f6f2f8a1101"
CALL = {"type": "tool_use", "id": "call_1", "name": "bash", "input": {"command": "ls"}}
RESULT = {"type": "tool_result", "tool_use_id": "call_1", "content": "a.txt"}
CONVERSATION = [
    {"role": "user", "content": "List the files."},
    {"role": "assistant", "content": [{"type": "text", "text": "Looking."}, CALL]},
    {"role": "user", "content": [RESULT]},
    {"role": "user", "content": "[harness] turn 1"},
]


def entries(messages=CONVERSATION, **kwargs):
    return conversation_to_session_entries(
        messages, session_id=SID, cwd="/work", **kwargs
    )


def test_rows_are_chained_by_parent():
    rows = entries()
    assert [r["type"] for r in rows] == ["user", "assistant", "user", "user"]
    assert rows[0]["parentUuid"] is None
    assert [r["parentUuid"] for r in rows[1:]] == [r["uuid"] for r in rows[:-1]]
    assert len({r["uuid"] for r in rows}) == 4
    for row in rows:
        assert row["sessionId"] == SID
        assert row["cwd"] == "/work"
        assert row["isSidechain"] is False
        assert row["version"] == __cli_version__


def test_content_is_copied_through_unchanged():
    rows = entries()
    assert rows[0]["message"] == {"role": "user", "content": "List the files."}
    assert rows[1]["message"]["content"] == [{"type": "text", "text": "Looking."}, CALL]
    assert rows[2]["message"] == {"role": "user", "content": [RESULT]}
    assert rows[3]["message"] == {"role": "user", "content": "[harness] turn 1"}
    # A copy: changing the entries later must not change the caller's history.
    rows[1]["message"]["content"][1]["name"] = "other"
    assert CALL["name"] == "bash"


def test_assistant_rows_look_like_api_messages():
    calling, plain = (
        entries()[1]["message"],
        entries(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello."},
                {"role": "user", "content": "Bye"},
            ]
        )[1]["message"],
    )
    assert calling["role"] == "assistant" and calling["type"] == "message"
    assert calling["stop_reason"] == "tool_use"
    assert calling["id"].startswith("msg_imported_")
    assert calling["usage"] == {"input_tokens": 0, "output_tokens": 0}
    assert plain["stop_reason"] == "end_turn"
    assert plain["content"] == [{"type": "text", "text": "Hello."}]


def test_entries_are_deterministic_and_json_safe():
    now = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    first, second = entries(now=now), entries(now=now)
    assert first == second
    assert json.loads(json.dumps(first)) == first
    assert first[-1]["timestamp"] == "2026-01-02T03:04:05.000Z"
    assert [r["timestamp"] for r in first] == sorted(r["timestamp"] for r in first)


def test_model_and_version_are_recorded():
    rows = entries(model="claude-x", cli_version="9.9.9")
    assert rows[1]["message"]["model"] == "claude-x"
    assert {r["version"] for r in rows} == {"9.9.9"}


def test_session_id_must_be_a_uuid():
    with pytest.raises(ValueError, match="UUID"):
        conversation_to_session_entries(
            CONVERSATION, session_id="../../etc", cwd="/work"
        )


@pytest.mark.parametrize(
    ("messages", "problem"),
    [
        ([], "empty"),
        ([{"role": "system", "content": "x"}], "unsupported role"),
        ([{"role": "user", "content": ""}], "empty content"),
        ([{"role": "user", "content": []}], "string or a list"),
        ([{"role": "user", "content": [{"text": "x"}]}], "without a type"),
        (CONVERSATION[:2], "no result"),
        (
            CONVERSATION[:3] + [{"role": "assistant", "content": "Done."}],
            "end with a user",
        ),
        (
            CONVERSATION[:2] + [{"role": "assistant", "content": "More."}],
            "no result before message 2",
        ),
        (
            CONVERSATION[:1] + [{"role": "user", "content": [RESULT]}],
            "answers no pending tool call",
        ),
        (
            CONVERSATION[:3]
            + [
                {"role": "assistant", "content": [CALL]},
                {"role": "user", "content": [RESULT]},
            ],
            "used twice",
        ),
        (
            [{"role": "user", "content": [CALL]}],
            "user message holds a tool_use",
        ),
        (
            CONVERSATION[:1] + [{"role": "assistant", "content": [RESULT]}],
            "assistant message holds a tool_result",
        ),
        (
            CONVERSATION[:1] + [{"role": "assistant", "content": [{**CALL, "id": ""}]}],
            "no id",
        ),
        (
            CONVERSATION[:1]
            + [{"role": "assistant", "content": [{**CALL, "input": "ls"}]}],
            "not an object",
        ),
    ],
)
def test_conversations_the_runtime_would_repair_are_refused(messages, problem):
    with pytest.raises(ValueError, match=problem):
        validate_conversation(messages)


def user_rows(messages):
    return [r["message"]["content"] for r in entries(messages) if r["type"] == "user"]


def test_a_user_turn_is_its_results_then_one_row_for_the_rest():
    """The layouts Claude Code sends on unchanged (see _rows)."""
    second = {**CALL, "id": "call_2"}
    other = {**RESULT, "tool_use_id": "call_2"}
    start = [
        {"role": "user", "content": "Go."},
        {"role": "assistant", "content": [CALL, second]},
    ]
    note = {"type": "text", "text": "N1"}
    # Results given one per message, then two notes: two rows, not four.
    assert user_rows(
        start
        + [
            {"role": "user", "content": [RESULT]},
            {"role": "user", "content": [other]},
            {"role": "user", "content": "N1"},
            {"role": "user", "content": [{"type": "text", "text": "N2"}]},
        ]
    )[1:] == [[RESULT, other], [note, {"type": "text", "text": "N2"}]]
    # Results and a note given in one message: still cut into two rows.
    assert user_rows(start + [{"role": "user", "content": [RESULT, other, note]}])[
        1:
    ] == [
        [RESULT, other],
        [note],
    ]
    # Plain text over several messages: one row, and a lone string stays a string.
    assert user_rows(
        [{"role": "user", "content": "One."}, {"role": "user", "content": "Two."}]
    ) == [[{"type": "text", "text": "One."}, {"type": "text", "text": "Two."}]]
    assert user_rows([{"role": "user", "content": "One."}]) == ["One."]


def test_a_result_after_other_content_of_its_turn_is_refused():
    with pytest.raises(ValueError, match="follows other content"):
        validate_conversation(
            [
                {"role": "user", "content": "Go."},
                {"role": "assistant", "content": [CALL]},
                {"role": "user", "content": "A note first."},
                {"role": "user", "content": [RESULT]},
            ]
        )


def test_trailing_tool_results_without_text_are_recognized():
    assert ends_with_tool_results_only(CONVERSATION[:3])
    assert not ends_with_tool_results_only(CONVERSATION)
    assert not ends_with_tool_results_only(CONVERSATION[:1])


def test_results_may_be_split_over_user_messages():
    second = {**CALL, "id": "call_2"}
    validate_conversation(
        [
            {"role": "user", "content": "Go."},
            {"role": "assistant", "content": [CALL, second]},
            {"role": "user", "content": [RESULT]},
            {
                "role": "user",
                "content": [{**RESULT, "tool_use_id": "call_2", "is_error": True}],
            },
        ]
    )


def test_import_writes_under_the_directory_key(tmp_path):
    async def run():
        store = InMemorySessionStore()
        sid = await import_conversation_to_store(
            CONVERSATION, store, directory=str(tmp_path), model="claude-x"
        )
        key = {"project_key": project_key_for_directory(tmp_path), "session_id": sid}
        rows = store.get_entries(key)
        assert [r["type"] for r in rows] == ["user", "assistant", "user", "user"]
        assert {r["sessionId"] for r in rows} == {sid}
        # The canonical path, which is what the resuming process reports.
        assert {r["cwd"] for r in rows} == {str(tmp_path.resolve())}

    anyio.run(run)


def test_import_refuses_before_touching_the_store():
    async def run():
        store = InMemorySessionStore()
        with pytest.raises(ValueError):
            await import_conversation_to_store(CONVERSATION[:2], store)
        assert store.size == 0

    anyio.run(run)


# --- What Claude Code told the model in earlier calls ---------------------------------------


def told(kind: str, number: int) -> dict:
    """A row as Claude Code writes one for something it told the model."""
    return {
        "type": "attachment",
        "uuid": f"0b0f3f6e-3c3b-4d0e-9c53-0f6f2f8a12{number:02d}",
        "parentUuid": "the-row-before-it-then",
        "sessionId": "the-session-it-was-written-in",
        "attachment": {"type": kind},
        "rendered": [{"content": f"<system-reminder>{kind}</system-reminder>"}],
    }


LONGER = CONVERSATION + [
    {"role": "assistant", "content": "One file."},
    {"role": "user", "content": "Thanks."},
]


def announced(after: int, *rows: dict, messages=LONGER) -> dict:
    return {
        "after": after,
        "digest": conversation_digest(messages[:after]),
        "rows": list(rows),
    }


def test_digest_names_what_the_model_reads():
    marked = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "List the files.",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
    ]
    plain_blocks = [
        {"role": "user", "content": [{"type": "text", "text": "List the files."}]}
    ]
    assert conversation_digest(marked) == conversation_digest(plain_blocks)
    assert conversation_digest(CONVERSATION) != conversation_digest(CONVERSATION[:1])
    other = [{"role": "user", "content": "List the folders."}]
    assert conversation_digest(other) != conversation_digest(CONVERSATION[:1])


def test_announcements_go_back_after_the_message_they_followed():
    first = announced(4, told("environment", 1), told("date", 2))
    rows, used = splice_announcements(entries(LONGER), LONGER, [first], session_id=SID)
    kinds = [r["type"] for r in rows]
    # The fourth message is the turn's text, in the third row; the rows follow it.
    assert kinds == [
        "user",
        "assistant",
        "user",
        "user",
        "attachment",
        "attachment",
        "assistant",
        "user",
    ]
    assert rows[0]["parentUuid"] is None
    assert [r["parentUuid"] for r in rows[1:]] == [r["uuid"] for r in rows[:-1]]
    assert {r["sessionId"] for r in rows} == {SID}
    # Otherwise as Claude Code wrote them.
    assert rows[4]["rendered"] == first["rows"][0]["rendered"]
    assert rows[4]["uuid"] == first["rows"][0]["uuid"]
    assert used == [first]
    # The caller's rows and entries are left as they were.
    assert first["rows"][0]["sessionId"] == "the-session-it-was-written-in"


def test_several_announcements_keep_their_places():
    early = announced(1, told("environment", 1))
    late = announced(4, told("date", 2))
    rows, used = splice_announcements(
        entries(LONGER), LONGER, [late, early], session_id=SID
    )
    assert [r["type"] for r in rows] == [
        "user",
        "attachment",
        "assistant",
        "user",
        "user",
        "attachment",
        "assistant",
        "user",
    ]
    assert used == [early, late]


@pytest.mark.parametrize(
    "item",
    [
        # Another conversation, or this one before the host edited it.
        {**announced(4, told("date", 1)), "digest": "0" * 64},
        announced(4, told("date", 1), messages=[{"role": "user", "content": "x"}] * 4),
        # Not where a user turn ends.
        announced(2, told("date", 1)),
        announced(3, told("date", 1)),
        # Beyond the conversation, or nowhere.
        {**announced(4, told("date", 1)), "after": 9},
        {**announced(4, told("date", 1)), "after": 0},
        {**announced(4, told("date", 1)), "after": True},
        # Rows that are not announcements are never written into a session.
        announced(4, {**told("date", 1), "type": "user"}),
        announced(4, {**told("prompt_snapshot", 1)}),
        announced(4, told("date", 1), "not a row"),
        announced(4),
        {"after": 4},
    ],
)
def test_an_announcement_that_does_not_fit_is_left_out(item):
    rows, used = splice_announcements(entries(LONGER), LONGER, [item], session_id=SID)
    assert used == []
    assert [r["type"] for r in rows] == [r["type"] for r in entries(LONGER)]
    assert [r["parentUuid"] for r in rows[1:]] == [r["uuid"] for r in rows[:-1]]


def test_announcement_rows_are_recognised_by_kind():
    rows = [
        told("environment", 1),
        told("model", 2),
        told("session_context", 3),
        told("date", 4),
        told("prompt_snapshot", 5),
        {"type": "api-request-route", "provider": "anthropic"},
        {"type": "assistant", "uuid": "a", "message": {}},
        {**told("date", 6), "uuid": None},
    ]
    assert [r["attachment"]["type"] for r in announcement_rows(rows)] == list(
        ANNOUNCEMENT_TYPES
    )
