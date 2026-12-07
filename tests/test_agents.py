"""Tests for normalising the ``agents`` option."""

import pytest

from claude_agent_sdk import AgentDefinition
from claude_agent_sdk._internal.agents import agents_to_dict


def test_agent_definition_is_converted():
    agents = {
        "reviewer": AgentDefinition(description="Reviews code", prompt="You review.")
    }

    assert agents_to_dict(agents) == {
        "reviewer": {"description": "Reviews code", "prompt": "You review."}
    }


def test_mapping_is_accepted_like_the_typescript_sdk():
    agents = {"reviewer": {"description": "Reviews code", "prompt": "You review."}}

    assert agents_to_dict(agents) == {
        "reviewer": {"description": "Reviews code", "prompt": "You review."}
    }


def test_none_fields_are_dropped():
    agents = {
        "reviewer": AgentDefinition(
            description="Reviews code", prompt="You review.", model="sonnet"
        )
    }

    assert agents_to_dict(agents) == {
        "reviewer": {
            "description": "Reviews code",
            "prompt": "You review.",
            "model": "sonnet",
        }
    }


def test_unknown_field_names_the_agent_and_the_field():
    with pytest.raises(TypeError) as excinfo:
        agents_to_dict({"reviewer": {"description": "x", "prompt": "y", "nope": 1}})

    message = str(excinfo.value)
    assert "reviewer" in message
    assert "nope" in message


def test_wrong_type_names_the_agent():
    with pytest.raises(TypeError) as excinfo:
        agents_to_dict({"reviewer": "not an agent"})

    message = str(excinfo.value)
    assert "reviewer" in message
    assert "str" in message
