"""Normalise the ``agents`` option into the wire format sent to the CLI."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from ..types import AgentDefinition


def agents_to_dict(
    agents: Mapping[str, AgentDefinition | Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Convert agent definitions into plain dicts for the initialize request.

    Accepts ``AgentDefinition`` instances as well as mappings that use the same
    field names, so TypeScript-style definitions work unchanged. A bad value
    raises a ``TypeError`` that names the offending agent, instead of the opaque
    ``asdict() should be called on dataclass instances``.
    """
    converted: dict[str, dict[str, Any]] = {}

    for name, agent_def in agents.items():
        if isinstance(agent_def, AgentDefinition):
            definition = agent_def
        elif isinstance(agent_def, Mapping):
            try:
                definition = AgentDefinition(**agent_def)
            except TypeError as exc:
                raise TypeError(
                    f"ClaudeAgentOptions.agents[{name!r}] does not match "
                    f"AgentDefinition: {exc}"
                ) from exc
        else:
            raise TypeError(
                f"ClaudeAgentOptions.agents[{name!r}] must be an AgentDefinition "
                f"or a mapping with its fields, got {type(agent_def).__name__}"
            )

        converted[name] = {
            key: value for key, value in asdict(definition).items() if value is not None
        }

    return converted
