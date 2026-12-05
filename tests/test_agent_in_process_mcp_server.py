"""Tests for in-process SDK MCP servers inside AgentDefinition.mcpServers.

Covers AgentInProcessMcpServerWarning and _agent_definition_to_wire: an
inline create_sdk_mcp_server() config in an agent's mcpServers cannot be
serialized (its ``instance`` is a live mcp.server.Server), so the wire
conversion replaces it with ``{"type": "sdk", "name": ...}`` and warns,
mirroring the TypeScript SDK's CLAUDE_SDK_AGENT_IN_PROCESS_SERVER.

Regression test for https://github.com/anthropics/claude-agent-sdk-python/issues/1594
"""

import json
import warnings
from typing import Any
from unittest.mock import AsyncMock, Mock

import anyio
import pytest

from claude_agent_sdk import (
    AgentDefinition,
    AgentInProcessMcpServerWarning,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    create_sdk_mcp_server,
    tool,
)
from claude_agent_sdk.types import (
    _agent_definition_to_wire,
    _get_agent_in_process_server_warning,
)


@tool("add", "add two numbers", {"a": int, "b": int})
async def _add(args: dict[str, Any]) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": str(args["a"] + args["b"])}]}


def _agent_with_sdk_server(**kwargs: Any) -> AgentDefinition:
    calc = create_sdk_mcp_server("calc", tools=[_add])
    return AgentDefinition(
        description="does math",
        prompt="use calc",
        mcpServers=[{"calc": calc}],
        **kwargs,
    )


class TestGetAgentInProcessServerWarning:
    """Direct tests of the message builder (mirrors the TS warning text)."""

    def test_names_agent_and_server(self):
        message = _get_agent_in_process_server_warning("math", "calc")
        assert 'Agent "math"' in message
        assert 'MCP server "calc"' in message

    def test_points_at_top_level_option(self):
        message = _get_agent_in_process_server_warning("math", "calc")
        assert "top-level mcp_servers option" in message
        assert "mcp__calc" in message


class TestAgentDefinitionToWire:
    """Direct tests of the shared wire conversion."""

    def test_sdk_server_instance_is_stripped(self):
        with pytest.warns(AgentInProcessMcpServerWarning):
            wire = _agent_definition_to_wire("math", _agent_with_sdk_server())
        assert wire["mcpServers"] == [{"calc": {"type": "sdk", "name": "calc"}}]

    def test_result_is_json_serializable(self):
        """The exact failure from #1594: json.dumps of the agents payload."""
        with pytest.warns(AgentInProcessMcpServerWarning):
            wire = _agent_definition_to_wire("math", _agent_with_sdk_server())
        json.dumps({"agents": wire})

    def test_warns_once_per_inline_server(self):
        agent = _agent_with_sdk_server()
        other = create_sdk_mcp_server("extra", tools=[_add])
        agent.mcpServers = [{"calc": agent.mcpServers[0]["calc"], "extra": other}]
        with pytest.warns(AgentInProcessMcpServerWarning) as record:
            wire = _agent_definition_to_wire("math", agent)
        assert len(record) == 2
        assert wire["mcpServers"] == [
            {
                "calc": {"type": "sdk", "name": "calc"},
                "extra": {"type": "sdk", "name": "extra"},
            }
        ]

    def test_server_name_entries_pass_through(self):
        agent = AgentDefinition(description="d", prompt="p", mcpServers=["calc"])
        with warnings.catch_warnings():
            warnings.simplefilter("error", AgentInProcessMcpServerWarning)
            wire = _agent_definition_to_wire("math", agent)
        assert wire["mcpServers"] == ["calc"]

    def test_external_server_configs_pass_through(self):
        stdio = {"command": "npx", "args": ["server"], "type": "stdio"}
        agent = AgentDefinition(
            description="d", prompt="p", mcpServers=[{"ext": stdio}]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", AgentInProcessMcpServerWarning)
            wire = _agent_definition_to_wire("math", agent)
        assert wire["mcpServers"] == [{"ext": stdio}]

    def test_sdk_config_without_instance_passes_through(self):
        """An already-serializable sdk reference needs no stripping or warning."""
        ref = {"type": "sdk", "name": "calc"}
        agent = AgentDefinition(description="d", prompt="p", mcpServers=[{"calc": ref}])
        with warnings.catch_warnings():
            warnings.simplefilter("error", AgentInProcessMcpServerWarning)
            wire = _agent_definition_to_wire("math", agent)
        assert wire["mcpServers"] == [{"calc": ref}]

    def test_no_mcp_servers_no_warning(self):
        agent = AgentDefinition(description="d", prompt="p")
        with warnings.catch_warnings():
            warnings.simplefilter("error", AgentInProcessMcpServerWarning)
            wire = _agent_definition_to_wire("math", agent)
        assert "mcpServers" not in wire


def _create_mock_transport():
    """Mock transport that answers every control request with success.

    Same pattern as tests/test_option_warnings.py: captures written payloads
    and answers control requests so connect() completes without a CLI.
    """
    transport = AsyncMock()
    transport.connect = AsyncMock()
    transport.close = AsyncMock()
    transport.end_input = AsyncMock()
    transport.is_ready = Mock(return_value=True)

    written_messages: list[str] = []

    async def mock_write(data):
        written_messages.append(data)

    transport.write = AsyncMock(side_effect=mock_write)

    async def control_protocol_generator():
        last_check = 0
        timeout_counter = 0
        while timeout_counter < 200:  # Avoid infinite loop
            await anyio.sleep(0.01)
            timeout_counter += 1
            for msg_str in written_messages[last_check:]:
                try:
                    msg = json.loads(msg_str.strip())
                    if msg.get("type") == "control_request":
                        yield {
                            "type": "control_response",
                            "response": {
                                "request_id": msg.get("request_id"),
                                "subtype": "success",
                                "response": {},
                            },
                        }
                except (json.JSONDecodeError, KeyError, AttributeError):
                    pass
            last_check = len(written_messages)

    transport.read_messages = control_protocol_generator
    transport.written_messages = written_messages
    return transport


class TestConnectWithInProcessAgentServer:
    """End-to-end: connect() must not die on json.dumps (issue #1594)."""

    @pytest.mark.anyio
    async def test_initialize_payload_is_serializable_and_stripped(self):
        transport = _create_mock_transport()
        options = ClaudeAgentOptions(agents={"math": _agent_with_sdk_server()})
        client = ClaudeSDKClient(options=options, transport=transport)
        with pytest.warns(AgentInProcessMcpServerWarning, match='Agent "math"'):
            try:
                await client.connect()
            finally:
                await client.disconnect()
        # The initialize request reached the wire: json.dumps no longer fails
        # on the in-process Server instance.
        agents_payloads = [
            json.loads(msg) for msg in transport.written_messages if '"agents"' in msg
        ]
        assert agents_payloads, "no initialize payload carried the agents"
        dumped = json.dumps(agents_payloads[0])
        assert '"instance"' not in dumped
        assert '"sdk"' in dumped or '"sdk"' in dumped

    @pytest.mark.anyio
    async def test_connect_without_agent_servers_stays_silent(self):
        transport = _create_mock_transport()
        options = ClaudeAgentOptions(
            agents={
                "math": AgentDefinition(
                    description="d", prompt="p", mcpServers=["calc"]
                )
            }
        )
        client = ClaudeSDKClient(options=options, transport=transport)
        with warnings.catch_warnings():
            warnings.simplefilter("error", AgentInProcessMcpServerWarning)
            try:
                await client.connect()
            finally:
                await client.disconnect()
