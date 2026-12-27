"""Tests for reload_plugins()."""

import json
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

import claude_agent_sdk
from claude_agent_sdk import (
    AgentInfo,
    ClaudeSDKClient,
    CLIConnectionError,
    ReloadedPluginInfo,
    ReloadPluginsCacheImpact,
    ReloadPluginsLspToolChange,
    SDKControlReloadPluginsResponse,
    SdkPluginConfig,
    SlashCommand,
)
from claude_agent_sdk._internal.query import Query

_BASE_RESPONSE: SDKControlReloadPluginsResponse = {
    "commands": [
        {
            "name": "greet",
            "description": "Greet a user",
            "argumentHint": "<name>",
            "aliases": ["hi"],
            "builtin": False,
        }
    ],
    "agents": [
        {
            "name": "reviewer",
            "description": "Review code changes",
            "model": "inherit",
        }
    ],
    "plugins": [
        {
            "name": "demo-plugin",
            "path": "/tmp/demo-plugin",
            "source": "local",
            "version": "1.0.0",
        }
    ],
    "mcpServers": [],
    "error_count": 0,
}


async def _reload(
    frame: dict[str, Any],
    **kwargs: Any,
) -> tuple[SDKControlReloadPluginsResponse, dict[str, Any]]:
    """Answer a reload_plugins request with frame; return result and request."""
    transport = AsyncMock()
    transport.is_ready = Mock(return_value=True)
    query = Query(transport=transport, is_streaming_mode=True)
    sent: dict[str, Any] = {}

    async def answer(line: str) -> None:
        control_request = json.loads(line)
        sent.update(control_request["request"])
        request_id = control_request["request_id"]
        query.pending_control_results[request_id] = {
            "request_id": request_id,
            **frame,
        }
        query.pending_control_responses[request_id].set()

    transport.write.side_effect = answer
    result = await query.reload_plugins(**kwargs)
    return result, sent


@pytest.mark.anyio
class TestReloadPlugins:
    async def test_default_sends_minimal_request_and_returns_response(self) -> None:
        result, sent = await _reload({"subtype": "success", "response": _BASE_RESPONSE})
        assert sent == {"subtype": "reload_plugins"}
        assert result == _BASE_RESPONSE

    async def test_hold_on_cache_impact_true(self) -> None:
        cache_impact: ReloadPluginsCacheImpact = {
            "mcp_servers_added": ["plugin:demo:tools"],
            "mcp_servers_removed": [],
            "lsp_tool_change": "adds",
        }
        expected: SDKControlReloadPluginsResponse = {
            **_BASE_RESPONSE,
            "held": True,
            "cache_impact": cache_impact,
        }
        result, sent = await _reload(
            {"subtype": "success", "response": expected},
            hold_on_cache_impact=True,
        )
        assert sent == {
            "subtype": "reload_plugins",
            "hold_on_cache_impact": True,
        }
        assert result == expected

    async def test_hold_on_cache_impact_false_omits_field(self) -> None:
        _, sent = await _reload(
            {"subtype": "success", "response": _BASE_RESPONSE},
            hold_on_cache_impact=False,
        )
        assert sent == {"subtype": "reload_plugins"}

    async def test_add_plugins_sent_and_copied(self) -> None:
        plugin: SdkPluginConfig = {"type": "local", "path": "/tmp/my-plugin"}
        plugins: list[SdkPluginConfig] = [plugin]

        transport = AsyncMock()
        transport.is_ready = Mock(return_value=True)
        query = Query(transport=transport, is_streaming_mode=True)
        sent_raw: list[str] = []

        async def answer(line: str) -> None:
            sent_raw.append(line)
            control_request = json.loads(line)
            request_id = control_request["request_id"]
            # Mutate caller inputs after write to confirm defensive copy.
            plugin["path"] = "/mutated"
            plugins.clear()
            query.pending_control_results[request_id] = {
                "subtype": "success",
                "request_id": request_id,
                "response": _BASE_RESPONSE,
            }
            query.pending_control_responses[request_id].set()

        transport.write.side_effect = answer
        result = await query.reload_plugins(add_plugins=plugins)
        assert result == _BASE_RESPONSE
        assert json.loads(sent_raw[0])["request"] == {
            "subtype": "reload_plugins",
            "add_plugins": [{"type": "local", "path": "/tmp/my-plugin"}],
        }

    @pytest.mark.parametrize("add_plugins", [None, []])
    async def test_empty_or_none_add_plugins_omits_field(
        self, add_plugins: list[SdkPluginConfig] | None
    ) -> None:
        _, sent = await _reload(
            {"subtype": "success", "response": _BASE_RESPONSE},
            add_plugins=add_plugins,
        )
        assert sent == {"subtype": "reload_plugins"}

    async def test_refuse_if_busy_true(self) -> None:
        _, sent = await _reload(
            {"subtype": "success", "response": _BASE_RESPONSE},
            refuse_if_busy=True,
        )
        assert sent == {
            "subtype": "reload_plugins",
            "refuse_if_busy": True,
        }

    async def test_refuse_if_busy_false_omits_field(self) -> None:
        _, sent = await _reload(
            {"subtype": "success", "response": _BASE_RESPONSE},
            refuse_if_busy=False,
        )
        assert sent == {"subtype": "reload_plugins"}

    async def test_combines_all_options(self) -> None:
        plugins: list[SdkPluginConfig] = [{"type": "local", "path": "/tmp/extra"}]
        result, sent = await _reload(
            {"subtype": "success", "response": _BASE_RESPONSE},
            hold_on_cache_impact=True,
            add_plugins=plugins,
            refuse_if_busy=True,
        )
        assert sent == {
            "subtype": "reload_plugins",
            "hold_on_cache_impact": True,
            "add_plugins": [{"type": "local", "path": "/tmp/extra"}],
            "refuse_if_busy": True,
        }
        assert result == _BASE_RESPONSE

    async def test_error_response_raises(self) -> None:
        transport = AsyncMock()
        transport.is_ready = Mock(return_value=True)
        query = Query(transport=transport, is_streaming_mode=True)

        async def answer(line: str) -> None:
            control_request = json.loads(line)
            request_id = control_request["request_id"]
            query.pending_control_results[request_id] = Exception("reload_plugins_busy")
            query.pending_control_responses[request_id].set()

        transport.write.side_effect = answer
        with pytest.raises(Exception, match="reload_plugins_busy"):
            await query.reload_plugins(refuse_if_busy=True)

    async def test_client_forwards_arguments_and_returns_result(self) -> None:
        client = ClaudeSDKClient()
        plugins: list[SdkPluginConfig] = [{"type": "local", "path": "/tmp/extra"}]
        client._query = AsyncMock()
        client._query.reload_plugins.return_value = _BASE_RESPONSE

        result = await client.reload_plugins(
            hold_on_cache_impact=True,
            add_plugins=plugins,
            refuse_if_busy=True,
        )

        assert result == _BASE_RESPONSE
        client._query.reload_plugins.assert_awaited_once_with(
            hold_on_cache_impact=True,
            add_plugins=plugins,
            refuse_if_busy=True,
        )

    async def test_client_needs_a_connection(self) -> None:
        with pytest.raises(CLIConnectionError, match="Not connected"):
            await ClaudeSDKClient().reload_plugins()


def test_public_exports() -> None:
    exported = [
        AgentInfo,
        ReloadedPluginInfo,
        ReloadPluginsCacheImpact,
        ReloadPluginsLspToolChange,
        SDKControlReloadPluginsResponse,
        SlashCommand,
    ]
    names = [
        "AgentInfo",
        "ReloadedPluginInfo",
        "ReloadPluginsCacheImpact",
        "ReloadPluginsLspToolChange",
        "SDKControlReloadPluginsResponse",
        "SlashCommand",
    ]
    for obj, name in zip(exported, names, strict=True):
        assert getattr(claude_agent_sdk, name) is obj
        assert name in claude_agent_sdk.__all__
