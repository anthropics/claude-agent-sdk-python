"""Agents are serialized before either client path starts a transport."""

import json
from unittest.mock import AsyncMock, Mock, patch

import anyio
import pytest

from claude_agent_sdk import AgentDefinition, ClaudeAgentOptions, ClaudeSDKClient, query
from claude_agent_sdk.types import _serialize_agents


def test_agent_definition_drops_none_fields():
    agent = AgentDefinition(
        description="Reviews code",
        prompt="You review code.",
        model="sonnet",
    )
    assert _serialize_agents({"reviewer": agent}) == {
        "reviewer": {
            "description": "Reviews code",
            "prompt": "You review code.",
            "model": "sonnet",
        }
    }


def test_mapping_matches_agent_definition():
    raw = {
        "description": "Reviews code",
        "prompt": "You review code.",
        "model": "sonnet",
    }
    assert _serialize_agents({"reviewer": raw}) == _serialize_agents(
        {"reviewer": AgentDefinition(**raw)}
    )


def test_unknown_key_names_agent():
    with pytest.raises(TypeError, match=r"agents\['reviewer'\]: unexpected key 'foo'"):
        _serialize_agents(
            {
                "reviewer": {
                    "description": "Reviews code",
                    "prompt": "You review code.",
                    "foo": 1,
                }
            }
        )


def test_missing_prompt_names_agent():
    with pytest.raises(
        TypeError, match=r"agents\['reviewer'\]: missing required field 'prompt'"
    ):
        _serialize_agents({"reviewer": {"description": "Reviews code"}})


def test_required_field_none_names_agent():
    with pytest.raises(
        TypeError, match=r"agents\['reviewer'\]: required field 'prompt' is None"
    ):
        _serialize_agents({"reviewer": {"description": "Reviews code", "prompt": None}})


def test_dict_of_agent_definition_typechecks(tmp_path):
    mypy_api = pytest.importorskip("mypy.api")
    source = (
        "from claude_agent_sdk.types import AgentDefinition, ClaudeAgentOptions\n"
        "agents: dict[str, AgentDefinition] = "
        '{"r": AgentDefinition(description="d", prompt="p")}\n'
        "ClaudeAgentOptions(agents=agents)\n"
    )
    path = tmp_path / "agents_options.py"
    path.write_text(source)
    # mypy loads a package __init__ when it follows a submodule. That file
    # imports the rest of the SDK. Skip every module but types.py.
    config = tmp_path / "mypy.ini"
    config.write_text(
        "[mypy]\n"
        "follow_imports = skip\n"
        "\n"
        "[mypy-claude_agent_sdk.types]\n"
        "follow_imports = silent\n"
        "\n"
        "[mypy-claude_agent_sdk]\n"
        "follow_imports = skip\n"
        "\n"
        "[mypy-claude_agent_sdk.*]\n"
        "follow_imports = skip\n"
        "\n"
        "[mypy-mcp]\n"
        "follow_imports = skip\n"
        "\n"
        "[mypy-mcp.*]\n"
        "follow_imports = skip\n"
    )
    stdout, stderr, status = mypy_api.run(
        [
            str(path),
            "--cache-dir",
            str(tmp_path / "mypy_cache"),
            "--config-file",
            str(config),
        ]
    )
    assert status == 0, stdout + stderr


def test_agent_definition_required_field_none_names_agent():
    agent = AgentDefinition(description="Reviews code", prompt=None)
    with pytest.raises(
        TypeError, match=r"agents\['reviewer'\]: required field 'prompt' is None"
    ):
        _serialize_agents({"reviewer": agent})


def test_set_tools_in_mapping_names_agent_and_field():
    with pytest.raises(
        TypeError,
        match=r"agents\['reviewer'\]: field 'tools' is not JSON serializable",
    ):
        _serialize_agents(
            {
                "reviewer": {
                    "description": "Reviews code",
                    "prompt": "You review code.",
                    "tools": {"Read"},
                }
            }
        )


def test_set_tools_in_agent_definition_names_agent_and_field():
    agent = AgentDefinition(
        description="Reviews code",
        prompt="You review code.",
        tools={"Read"},  # type: ignore[arg-type]
    )
    with pytest.raises(
        TypeError,
        match=r"agents\['reviewer'\]: field 'tools' is not JSON serializable",
    ):
        _serialize_agents({"reviewer": agent})


def test_unencodable_nested_mcp_server_names_agent_and_field():
    with pytest.raises(
        TypeError,
        match=r"agents\['reviewer'\]: field 'mcpServers' is not JSON serializable",
    ):
        _serialize_agents(
            {
                "reviewer": {
                    "description": "Reviews code",
                    "prompt": "You review code.",
                    "mcpServers": [{"srv": {"command": "x", "args": {"a"}}}],
                }
            }
        )


def test_tuple_tools_still_serialize():
    result = _serialize_agents(
        {
            "reviewer": {
                "description": "Reviews code",
                "prompt": "You review code.",
                "tools": ("Read", "Grep"),
            }
        }
    )
    assert result is not None
    assert json.loads(json.dumps(result))["reviewer"]["tools"] == ["Read", "Grep"]


def test_unencodable_agent_does_not_start_transport():
    """A set-valued field fails before either client path builds a transport."""
    options = ClaudeAgentOptions(
        agents={
            "reviewer": {
                "description": "Reviews code",
                "prompt": "You review code.",
                "tools": {"Read"},
            }
        }
    )

    async def _query():
        with patch(
            "claude_agent_sdk._internal.client.SubprocessCLITransport"
        ) as mock_transport_class:
            with pytest.raises(TypeError, match=r"agents\['reviewer'\]: field 'tools'"):
                async for _ in query(prompt="hi", options=options):
                    pass
            mock_transport_class.assert_not_called()

    async def _sdk_client():
        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            with pytest.raises(TypeError, match=r"agents\['reviewer'\]: field 'tools'"):
                await ClaudeSDKClient(options=options).connect()
            mock_transport_class.assert_not_called()

    anyio.run(_query)
    anyio.run(_sdk_client)


def test_non_mapping_names_agent_and_type():
    with pytest.raises(TypeError, match=r"agents\['reviewer'\].*\bstr\b"):
        _serialize_agents({"reviewer": "nope"})


def test_invalid_agent_does_not_start_transport():
    """Both client paths raise before constructing the CLI transport."""
    options = ClaudeAgentOptions(
        agents={"reviewer": {"description": "Reviews code", "foo": 1}}
    )

    async def _query():
        with patch(
            "claude_agent_sdk._internal.client.SubprocessCLITransport"
        ) as mock_transport_class:
            with pytest.raises(TypeError, match=r"agents\['reviewer'\]"):
                async for _ in query(prompt="hi", options=options):
                    pass
            mock_transport_class.assert_not_called()

    async def _sdk_client():
        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            with pytest.raises(TypeError, match=r"agents\['reviewer'\]"):
                await ClaudeSDKClient(options=options).connect()
            mock_transport_class.assert_not_called()

    anyio.run(_query)
    anyio.run(_sdk_client)


_DICT_AGENT = {
    "reviewer": {"description": "Reviews code", "prompt": "You review code."}
}


def _mock_transport():
    """Transport that records writes and answers the initialize control request."""
    written: list[str] = []
    transport = AsyncMock()
    transport.is_ready = Mock(return_value=True)

    async def _write(data: str) -> None:
        written.append(data)

    transport.write = AsyncMock(side_effect=_write)

    async def _read():
        for _ in range(200):
            for raw in written:
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                request = msg.get("request") or {}
                if (
                    msg.get("type") == "control_request"
                    and request.get("subtype") == "initialize"
                ):
                    yield {
                        "type": "control_response",
                        "response": {
                            "request_id": msg.get("request_id"),
                            "subtype": "success",
                            "response": {},
                        },
                    }
                    return
            await anyio.sleep(0.01)

    transport.read_messages = _read
    return transport, written


def _initialize_agents(written: list[str]) -> dict:
    for raw in written:
        msg = json.loads(raw)
        request = msg.get("request") or {}
        if (
            msg.get("type") == "control_request"
            and request.get("subtype") == "initialize"
        ):
            return request["agents"]
    raise AssertionError("no initialize request")


def test_dict_agent_reaches_initialize_request():
    """A plain dict agent is on the initialize control request."""
    options = ClaudeAgentOptions(agents=_DICT_AGENT)

    async def _query() -> None:
        transport, written = _mock_transport()
        with patch(
            "claude_agent_sdk._internal.client.SubprocessCLITransport",
            return_value=transport,
        ):
            async for _ in query(prompt="hi", options=options):
                pass
        assert _initialize_agents(written) == _DICT_AGENT

    async def _connect() -> None:
        transport, written = _mock_transport()
        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport",
            return_value=transport,
        ):
            client = ClaudeSDKClient(options=options)
            await client.connect()
            await client.disconnect()
        assert _initialize_agents(written) == _DICT_AGENT

    anyio.run(_query)
    anyio.run(_connect)
