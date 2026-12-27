"""TypedDict tool schemas in a module whose annotations are strings."""

from __future__ import annotations

from typing import Annotated, TypedDict

from typing_extensions import NotRequired, ReadOnly, Required

from claude_agent_sdk import _typeddict_to_json_schema as typeddict_to_json_schema


class _Total(TypedDict):
    needed: str
    extra: NotRequired[int]
    described: Annotated[NotRequired[int], "Described"]
    read_only: ReadOnly[NotRequired[int]]


class _Partial(TypedDict, total=False):
    needed: Required[str]
    extra: int


def test_not_required_keys_are_left_out() -> None:
    assert typeddict_to_json_schema(_Total)["required"] == ["needed"]


def test_required_key_under_total_false_is_listed() -> None:
    assert typeddict_to_json_schema(_Partial)["required"] == ["needed"]
