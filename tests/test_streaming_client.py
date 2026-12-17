"""Tests for ClaudeSDKClient streaming functionality and query() with async iterables."""

import json
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import anyio
import pytest

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    CLIConnectionError,
    ResultMessage,
    TextBlock,
    UserMessage,
    create_sdk_mcp_server,
    query,
)
from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport


def create_mock_transport(with_init_response=True):
    """Create a properly configured mock transport.

    Args:
        with_init_response: If True, automatically respond to initialization request
    """
    mock_transport = AsyncMock()
    mock_transport.connect = AsyncMock()
    mock_transport.close = AsyncMock()
    mock_transport.end_input = AsyncMock()
    mock_transport.write = AsyncMock()
    mock_transport.is_ready = Mock(return_value=True)

    # Track written messages to simulate control protocol responses
    written_messages = []

    async def mock_write(data):
        written_messages.append(data)

    mock_transport.write.side_effect = mock_write

    # Default read_messages to handle control protocol
    async def control_protocol_generator():
        # Wait for initialization request if needed
        if with_init_response:
            # Wait a bit for the write to happen
            await anyio.sleep(0.01)

            # Check if initialization was requested
            for msg_str in written_messages:
                try:
                    msg = json.loads(msg_str.strip())
                    if (
                        msg.get("type") == "control_request"
                        and msg.get("request", {}).get("subtype") == "initialize"
                    ):
                        # Send initialization response
                        yield {
                            "type": "control_response",
                            "response": {
                                "request_id": msg.get("request_id"),
                                "subtype": "success",
                                "commands": [],
                                "output_style": "default",
                            },
                        }
                        break
                except (json.JSONDecodeError, KeyError, AttributeError):
                    pass

            # Keep checking for other control requests (like interrupt)
            last_check = len(written_messages)
            timeout_counter = 0
            while timeout_counter < 100:  # Avoid infinite loop
                await anyio.sleep(0.01)
                timeout_counter += 1

                # Check for new messages
                for msg_str in written_messages[last_check:]:
                    try:
                        msg = json.loads(msg_str.strip())
                        if msg.get("type") == "control_request":
                            subtype = msg.get("request", {}).get("subtype")
                            if subtype == "interrupt":
                                # Send interrupt response
                                yield {
                                    "type": "control_response",
                                    "response": {
                                        "request_id": msg.get("request_id"),
                                        "subtype": "success",
                                    },
                                }
                                return  # End after interrupt
                    except (json.JSONDecodeError, KeyError, AttributeError):
                        pass
                last_check = len(written_messages)

        # Then end the stream
        return

    mock_transport.read_messages = control_protocol_generator
    return mock_transport


def _create_mock_transport_with_control_responses(
    fail_subtypes: set[str] | None = None,
):
    """Create a mock transport that responds with success to all control requests.

    Useful for testing client methods that send control requests (e.g.
    reconnect_mcp_server, toggle_mcp_server) without needing to special-case
    each subtype in the mock.

    Args:
        fail_subtypes: Request subtypes to answer with an error response instead
            of success, so the caller can exercise the failure path.
    """
    fail_subtypes = fail_subtypes or set()
    mock_transport = AsyncMock()
    mock_transport.connect = AsyncMock()
    mock_transport.close = AsyncMock()
    mock_transport.end_input = AsyncMock()
    mock_transport.is_ready = Mock(return_value=True)

    written_messages: list[str] = []

    async def mock_write(data):
        written_messages.append(data)

    mock_transport.write = AsyncMock(side_effect=mock_write)

    async def control_protocol_generator():
        # Poll for control requests and respond with success to each one.
        last_check = 0
        timeout_counter = 0
        while timeout_counter < 200:  # Avoid infinite loop
            await anyio.sleep(0.01)
            timeout_counter += 1

            for msg_str in written_messages[last_check:]:
                try:
                    msg = json.loads(msg_str.strip())
                    if msg.get("type") == "control_request":
                        subtype = msg.get("request", {}).get("subtype")
                        if subtype in fail_subtypes:
                            yield {
                                "type": "control_response",
                                "response": {
                                    "request_id": msg.get("request_id"),
                                    "subtype": "error",
                                    "error": f"{subtype} failed",
                                },
                            }
                        else:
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

    mock_transport.read_messages = control_protocol_generator
    return mock_transport


def _find_control_requests(mock_transport, subtype: str) -> list[dict[str, Any]]:
    """Return every control request of `subtype` written to the transport, in order."""
    requests: list[dict[str, Any]] = []
    for call in mock_transport.write.call_args_list:
        try:
            msg = json.loads(call[0][0].strip())
        except (json.JSONDecodeError, AttributeError):
            continue
        req = msg.get("request", {})
        if msg.get("type") == "control_request" and req.get("subtype") == subtype:
            requests.append(req)
    return requests


def _find_control_request(mock_transport, subtype: str) -> dict[str, Any] | None:
    """Return the first control request of `subtype` written to the transport."""
    requests = _find_control_requests(mock_transport, subtype)
    return requests[0] if requests else None


class TestClaudeSDKClientStreaming:
    """Test ClaudeSDKClient streaming functionality."""

    @pytest.mark.anyio
    async def test_auto_connect_with_context_manager(self):
        """Test automatic connection when using context manager."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = create_mock_transport()
            mock_transport_class.return_value = mock_transport

            async with ClaudeSDKClient() as client:
                # Verify connect was called
                mock_transport.connect.assert_called_once()
                assert client._transport is mock_transport

            # Verify disconnect was called on exit
            mock_transport.close.assert_called_once()

    @pytest.mark.anyio
    async def test_manual_connect_disconnect(self):
        """Test manual connect and disconnect."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = create_mock_transport()
            mock_transport_class.return_value = mock_transport

            client = ClaudeSDKClient()
            await client.connect()

            # Verify connect was called
            mock_transport.connect.assert_called_once()
            assert client._transport is mock_transport

            await client.disconnect()
            # Verify disconnect was called
            mock_transport.close.assert_called_once()
            assert client._transport is None

    @pytest.mark.anyio
    async def test_connect_with_string_prompt(self):
        """Test connecting with a string prompt writes it as a user message."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = create_mock_transport()
            mock_transport_class.return_value = mock_transport

            client = ClaudeSDKClient()
            await client.connect("Hello Claude")

            # Verify the string prompt was written as a user message to stdin.
            # Previously the string was stored but never sent, causing
            # receive_messages() to hang indefinitely (#766).
            user_messages = [
                json.loads(call.args[0].strip())
                for call in mock_transport.write.call_args_list
                if '"type": "user"' in call.args[0]
            ]
            assert len(user_messages) == 1
            assert user_messages[0]["message"]["content"] == "Hello Claude"
            assert user_messages[0]["session_id"] == "default"

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        ("option", "field"),
        [
            ("forward_subagent_text", "forwardSubagentText"),
            ("ask_when_auto_mode_cannot_check", "askWhenAutoModeCannotCheck"),
        ],
    )
    async def test_boolean_option_sent_in_initialize(self, option, field):
        """The option is sent in initialize; omitted by default."""

        async def initialize_request_for(options: ClaudeAgentOptions) -> dict:
            with patch(
                "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
            ) as mock_transport_class:
                mock_transport = create_mock_transport()
                mock_transport_class.return_value = mock_transport
                async with ClaudeSDKClient(options=options):
                    pass
            requests = [
                json.loads(call.args[0].strip())
                for call in mock_transport.write.call_args_list
                if '"subtype": "initialize"' in call.args[0]
            ]
            assert len(requests) == 1
            return requests[0]["request"]

        enabled = await initialize_request_for(ClaudeAgentOptions(**{option: True}))
        assert enabled[field] is True

        default = await initialize_request_for(ClaudeAgentOptions())
        assert field not in default

    @pytest.mark.anyio
    async def test_connect_with_async_iterable(self):
        """Test connecting with an async iterable."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = create_mock_transport()
            mock_transport_class.return_value = mock_transport

            async def message_stream():
                yield {"type": "user", "message": {"role": "user", "content": "Hi"}}
                yield {
                    "type": "user",
                    "message": {"role": "user", "content": "Bye"},
                }

            client = ClaudeSDKClient()
            stream = message_stream()
            await client.connect(stream)

            # Verify transport was created with async iterable
            call_kwargs = mock_transport_class.call_args.kwargs
            # Should be the same async iterator
            assert call_kwargs["prompt"] is stream

    @pytest.mark.anyio
    async def test_query(self):
        """Test sending a query."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = create_mock_transport()
            mock_transport_class.return_value = mock_transport

            async with ClaudeSDKClient() as client:
                await client.query("Test message")

                # Verify write was called with correct format
                # Should have at least 2 writes: init request and user message
                assert mock_transport.write.call_count >= 2

                # Find the user message in the write calls
                user_msg_found = False
                for call in mock_transport.write.call_args_list:
                    data = call[0][0]
                    try:
                        msg = json.loads(data.strip())
                        if msg.get("type") == "user":
                            assert msg["message"]["content"] == "Test message"
                            assert msg["session_id"] == "default"
                            user_msg_found = True
                            break
                    except (json.JSONDecodeError, KeyError, AttributeError):
                        pass
                assert user_msg_found, "User message not found in write calls"

    @pytest.mark.anyio
    async def test_send_message_with_session_id(self):
        """Test sending a message with custom session ID."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = create_mock_transport()
            mock_transport_class.return_value = mock_transport

            async with ClaudeSDKClient() as client:
                await client.query("Test", session_id="custom-session")

                # Find the user message with custom session ID
                session_found = False
                for call in mock_transport.write.call_args_list:
                    data = call[0][0]
                    try:
                        msg = json.loads(data.strip())
                        if msg.get("type") == "user":
                            assert msg["session_id"] == "custom-session"
                            session_found = True
                            break
                    except (json.JSONDecodeError, KeyError, AttributeError):
                        pass
                assert session_found, "User message with custom session not found"

    @pytest.mark.anyio
    async def test_send_message_not_connected(self):
        """Test sending message when not connected raises error."""

        client = ClaudeSDKClient()
        with pytest.raises(CLIConnectionError, match="Not connected"):
            await client.query("Test")

    @pytest.mark.anyio
    async def test_receive_messages(self):
        """Test receiving messages."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = create_mock_transport()
            mock_transport_class.return_value = mock_transport

            # Mock the message stream with control protocol support
            async def mock_receive():
                # First handle initialization
                await anyio.sleep(0.01)
                written = mock_transport.write.call_args_list
                for call in written:
                    data = call[0][0]
                    try:
                        msg = json.loads(data.strip())
                        if (
                            msg.get("type") == "control_request"
                            and msg.get("request", {}).get("subtype") == "initialize"
                        ):
                            yield {
                                "type": "control_response",
                                "response": {
                                    "request_id": msg.get("request_id"),
                                    "subtype": "success",
                                    "commands": [],
                                    "output_style": "default",
                                },
                            }
                            break
                    except (json.JSONDecodeError, KeyError, AttributeError):
                        pass

                # Then yield the actual messages
                yield {
                    "type": "assistant",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Hello!"}],
                        "model": "claude-opus-4-1-20250805",
                    },
                }
                yield {
                    "type": "user",
                    "message": {"role": "user", "content": "Hi there"},
                }

            mock_transport.read_messages = mock_receive

            async with ClaudeSDKClient() as client:
                messages = []
                async for msg in client.receive_messages():
                    messages.append(msg)
                    if len(messages) == 2:
                        break

                assert len(messages) == 2
                assert isinstance(messages[0], AssistantMessage)
                assert isinstance(messages[0].content[0], TextBlock)
                assert messages[0].content[0].text == "Hello!"
                assert isinstance(messages[1], UserMessage)
                assert messages[1].content == "Hi there"

    @pytest.mark.anyio
    async def test_receive_response(self):
        """Test receive_response stops at ResultMessage."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = create_mock_transport()
            mock_transport_class.return_value = mock_transport

            # Mock the message stream with control protocol support
            async def mock_receive():
                # First handle initialization
                await anyio.sleep(0.01)
                written = mock_transport.write.call_args_list
                for call in written:
                    data = call[0][0]
                    try:
                        msg = json.loads(data.strip())
                        if (
                            msg.get("type") == "control_request"
                            and msg.get("request", {}).get("subtype") == "initialize"
                        ):
                            yield {
                                "type": "control_response",
                                "response": {
                                    "request_id": msg.get("request_id"),
                                    "subtype": "success",
                                    "commands": [],
                                    "output_style": "default",
                                },
                            }
                            break
                    except (json.JSONDecodeError, KeyError, AttributeError):
                        pass

                # Then yield the actual messages
                yield {
                    "type": "assistant",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Answer"}],
                        "model": "claude-opus-4-1-20250805",
                    },
                }
                yield {
                    "type": "result",
                    "subtype": "success",
                    "duration_ms": 1000,
                    "duration_api_ms": 800,
                    "is_error": False,
                    "num_turns": 1,
                    "session_id": "test",
                    "total_cost_usd": 0.001,
                }
                # This should not be yielded
                yield {
                    "type": "assistant",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Should not see this"}],
                    },
                    "model": "claude-opus-4-1-20250805",
                }

            mock_transport.read_messages = mock_receive

            async with ClaudeSDKClient() as client:
                messages = []
                async for msg in client.receive_response():
                    messages.append(msg)

                # Should only get 2 messages (assistant + result)
                assert len(messages) == 2
                assert isinstance(messages[0], AssistantMessage)
                assert isinstance(messages[1], ResultMessage)

    @pytest.mark.anyio
    async def test_interrupt(self):
        """Test interrupt functionality."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = create_mock_transport()
            mock_transport_class.return_value = mock_transport

            async with ClaudeSDKClient() as client:
                # Interrupt is now handled via control protocol
                await client.interrupt()
                # Check that a control request was sent via write
                write_calls = mock_transport.write.call_args_list
                interrupt_found = False
                for call in write_calls:
                    data = call[0][0]
                    try:
                        msg = json.loads(data.strip())
                        if (
                            msg.get("type") == "control_request"
                            and msg.get("request", {}).get("subtype") == "interrupt"
                        ):
                            interrupt_found = True
                            break
                    except (json.JSONDecodeError, KeyError, AttributeError):
                        pass
                assert interrupt_found, "Interrupt control request not found"

    @pytest.mark.anyio
    async def test_interrupt_not_connected(self):
        """Test interrupt when not connected raises error."""

        client = ClaudeSDKClient()
        with pytest.raises(CLIConnectionError, match="Not connected"):
            await client.interrupt()

    @pytest.mark.anyio
    async def test_reconnect_mcp_server(self):
        """Test reconnect_mcp_server sends correct control request."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = _create_mock_transport_with_control_responses()
            mock_transport_class.return_value = mock_transport

            async with ClaudeSDKClient() as client:
                await client.reconnect_mcp_server("my-server")
                # Check that a control request was sent via write
                write_calls = mock_transport.write.call_args_list
                request_found = False
                for call in write_calls:
                    data = call[0][0]
                    try:
                        msg = json.loads(data.strip())
                        req = msg.get("request", {})
                        if (
                            msg.get("type") == "control_request"
                            and req.get("subtype") == "mcp_reconnect"
                        ):
                            # Verify wire format uses camelCase serverName
                            assert req.get("serverName") == "my-server"
                            request_found = True
                            break
                    except (json.JSONDecodeError, KeyError, AttributeError):
                        pass
                assert request_found, "mcp_reconnect control request not found"

    @pytest.mark.anyio
    async def test_reconnect_mcp_server_not_connected(self):
        """Test reconnect_mcp_server when not connected raises error."""

        client = ClaudeSDKClient()
        with pytest.raises(CLIConnectionError, match="Not connected"):
            await client.reconnect_mcp_server("my-server")

    @pytest.mark.anyio
    async def test_toggle_mcp_server(self):
        """Test toggle_mcp_server sends correct control request."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = _create_mock_transport_with_control_responses()
            mock_transport_class.return_value = mock_transport

            async with ClaudeSDKClient() as client:
                await client.toggle_mcp_server("my-server", False)
                # Check that a control request was sent via write
                write_calls = mock_transport.write.call_args_list
                request_found = False
                for call in write_calls:
                    data = call[0][0]
                    try:
                        msg = json.loads(data.strip())
                        req = msg.get("request", {})
                        if (
                            msg.get("type") == "control_request"
                            and req.get("subtype") == "mcp_toggle"
                        ):
                            # Verify wire format uses camelCase serverName
                            assert req.get("serverName") == "my-server"
                            assert req.get("enabled") is False
                            request_found = True
                            break
                    except (json.JSONDecodeError, KeyError, AttributeError):
                        pass
                assert request_found, "mcp_toggle control request not found"

    @pytest.mark.anyio
    async def test_toggle_mcp_server_enabled_true(self):
        """Test toggle_mcp_server with enabled=True."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = _create_mock_transport_with_control_responses()
            mock_transport_class.return_value = mock_transport

            async with ClaudeSDKClient() as client:
                await client.toggle_mcp_server("other-server", True)
                write_calls = mock_transport.write.call_args_list
                request_found = False
                for call in write_calls:
                    data = call[0][0]
                    try:
                        msg = json.loads(data.strip())
                        req = msg.get("request", {})
                        if (
                            msg.get("type") == "control_request"
                            and req.get("subtype") == "mcp_toggle"
                        ):
                            assert req.get("serverName") == "other-server"
                            assert req.get("enabled") is True
                            request_found = True
                            break
                    except (json.JSONDecodeError, KeyError, AttributeError):
                        pass
                assert request_found, "mcp_toggle control request not found"

    @pytest.mark.anyio
    async def test_toggle_mcp_server_not_connected(self):
        """Test toggle_mcp_server when not connected raises error."""

        client = ClaudeSDKClient()
        with pytest.raises(CLIConnectionError, match="Not connected"):
            await client.toggle_mcp_server("my-server", True)

    @pytest.mark.anyio
    async def test_set_mcp_servers(self):
        """Test set_mcp_servers sends correct control request."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = _create_mock_transport_with_control_responses()
            mock_transport_class.return_value = mock_transport

            async with ClaudeSDKClient() as client:
                await client.set_mcp_servers(
                    {
                        "my-http": {
                            "type": "http",
                            "url": "https://example.com/mcp",
                            "headers": {"Authorization": "Bearer TOK"},
                        }
                    }
                )
                req = _find_control_request(mock_transport, "mcp_set_servers")
                assert req is not None, "mcp_set_servers control request not found"
                assert req["servers"] == {
                    "my-http": {
                        "type": "http",
                        "url": "https://example.com/mcp",
                        "headers": {"Authorization": "Bearer TOK"},
                    }
                }

    @pytest.mark.anyio
    async def test_set_mcp_servers_preserves_registered_sdk_servers(self):
        """An authoritative replace must not drop the in-process SDK servers.

        mcp_set_servers replaces the whole dynamically-managed set, so a push
        that named only the external server would silently remove the SDK
        server's tools from the running session.
        """

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = _create_mock_transport_with_control_responses()
            mock_transport_class.return_value = mock_transport

            sdk_server = create_sdk_mcp_server(name="my-tools", tools=[])
            options = ClaudeAgentOptions(mcp_servers={"my-tools": sdk_server})

            async with ClaudeSDKClient(options=options) as client:
                await client.set_mcp_servers(
                    {"my-http": {"type": "http", "url": "https://example.com/mcp"}}
                )
                req = _find_control_request(mock_transport, "mcp_set_servers")
                assert req is not None, "mcp_set_servers control request not found"
                servers = req["servers"]
                # The SDK server is re-sent instance-stripped, exactly as at startup.
                assert servers["my-tools"] == {"type": "sdk", "name": "my-tools"}
                assert servers["my-http"] == {
                    "type": "http",
                    "url": "https://example.com/mcp",
                }

    @pytest.mark.anyio
    async def test_set_mcp_servers_registers_a_new_sdk_server_and_strips_instance(self):
        """A new SDK server is registered in-process and its instance never hits the CLI."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = _create_mock_transport_with_control_responses()
            mock_transport_class.return_value = mock_transport

            sdk_server = create_sdk_mcp_server(name="late-tools", tools=[])

            async with ClaudeSDKClient() as client:
                await client.set_mcp_servers({"late-tools": sdk_server})

                req = _find_control_request(mock_transport, "mcp_set_servers")
                assert req is not None, "mcp_set_servers control request not found"
                # instance is not JSON-serializable and is stripped before the wire.
                assert req["servers"]["late-tools"] == {
                    "type": "sdk",
                    "name": "late-tools",
                }
                # ...but it IS registered so its tool calls route back in-process.
                assert client._query is not None
                assert "late-tools" in client._query.sdk_mcp_servers

    @pytest.mark.anyio
    async def test_set_mcp_servers_replacement_is_not_resurrected_by_a_later_call(self):
        """Replacing an SDK server by name must not come back on the next call.

        The payload is pre-seeded from the local SDK registry, so a replaced
        server left registered there would be silently re-sent -- and, because
        mcp_set_servers is authoritative, would overwrite the external server
        that took its name.
        """

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = _create_mock_transport_with_control_responses()
            mock_transport_class.return_value = mock_transport

            sdk_server = create_sdk_mcp_server(name="tools", tools=[])
            options = ClaudeAgentOptions(mcp_servers={"tools": sdk_server})

            async with ClaudeSDKClient(options=options) as client:
                # Take over the SDK server's name with an external server.
                await client.set_mcp_servers(
                    {"tools": {"type": "http", "url": "https://example.com/mcp"}}
                )
                assert client._query is not None
                assert "tools" not in client._query.sdk_mcp_servers
                assert "tools" not in client._query._sdk_mcp_bridges

                # A later authoritative push that never mentions "tools".
                await client.set_mcp_servers(
                    {"other": {"type": "http", "url": "https://example.com/other"}}
                )

                requests = _find_control_requests(mock_transport, "mcp_set_servers")
                assert len(requests) == 2, "expected two mcp_set_servers requests"
                second = requests[1]["servers"]
                assert "other" in second
                # The replaced SDK server must not be reintroduced.
                assert "tools" not in second

    @pytest.mark.anyio
    async def test_set_mcp_servers_closes_a_bridge_replaced_by_an_external_server(self):
        """A replaced in-process server is stopped, not just deregistered.

        _close_impl only acloses bridges still in _sdk_mcp_bridges, and the
        session's task is detached rather than tracked in _child_tasks, so a
        bridge dropped without aclose() would run for the rest of the process.
        """

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = _create_mock_transport_with_control_responses()
            mock_transport_class.return_value = mock_transport

            sdk_server = create_sdk_mcp_server(name="tools", tools=[])
            options = ClaudeAgentOptions(mcp_servers={"tools": sdk_server})

            async with ClaudeSDKClient(options=options) as client:
                assert client._query is not None
                old_bridge = client._query._sdk_mcp_bridges["tools"]

                await client.set_mcp_servers(
                    {"tools": {"type": "http", "url": "https://example.com/mcp"}}
                )

                assert "tools" not in client._query._sdk_mcp_bridges
                assert old_bridge._closed is True

    @pytest.mark.anyio
    async def test_set_mcp_servers_closes_a_bridge_replaced_by_a_new_sdk_server(self):
        """Re-registering a name hands its traffic to a new bridge; stop the old one."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = _create_mock_transport_with_control_responses()
            mock_transport_class.return_value = mock_transport

            options = ClaudeAgentOptions(
                mcp_servers={"tools": create_sdk_mcp_server(name="tools", tools=[])}
            )

            async with ClaudeSDKClient(options=options) as client:
                assert client._query is not None
                old_bridge = client._query._sdk_mcp_bridges["tools"]

                replacement = create_sdk_mcp_server(name="tools", tools=[])
                await client.set_mcp_servers({"tools": replacement})

                new_bridge = client._query._sdk_mcp_bridges["tools"]
                assert new_bridge is not old_bridge
                assert old_bridge._closed is True
                assert client._query.sdk_mcp_servers["tools"] is replacement["instance"]

    @pytest.mark.anyio
    async def test_set_mcp_servers_leaves_local_state_untouched_on_failure(self):
        """A rejected control request must not leave a half-applied local registry.

        Registering before the CLI has accepted the set would leave this process
        routing tools for a server the CLI never received.
        """

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = _create_mock_transport_with_control_responses(
                fail_subtypes={"mcp_set_servers"}
            )
            mock_transport_class.return_value = mock_transport

            sdk_server = create_sdk_mcp_server(name="late-tools", tools=[])

            async with ClaudeSDKClient() as client:
                with pytest.raises(Exception, match="mcp_set_servers failed"):
                    await client.set_mcp_servers({"late-tools": sdk_server})

                assert client._query is not None
                assert "late-tools" not in client._query.sdk_mcp_servers
                assert "late-tools" not in client._query._sdk_mcp_bridges

    @pytest.mark.anyio
    async def test_set_mcp_servers_not_connected(self):
        """Test set_mcp_servers when not connected raises error."""

        client = ClaudeSDKClient()
        with pytest.raises(CLIConnectionError, match="Not connected"):
            await client.set_mcp_servers({})

    @pytest.mark.anyio
    async def test_stop_task(self):
        """Test stop_task sends correct control request with task_id."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = _create_mock_transport_with_control_responses()
            mock_transport_class.return_value = mock_transport

            async with ClaudeSDKClient() as client:
                await client.stop_task("task-abc123")
                # Check that a control request was sent via write
                write_calls = mock_transport.write.call_args_list
                request_found = False
                for call in write_calls:
                    data = call[0][0]
                    try:
                        msg = json.loads(data.strip())
                        req = msg.get("request", {})
                        if (
                            msg.get("type") == "control_request"
                            and req.get("subtype") == "stop_task"
                        ):
                            assert req.get("task_id") == "task-abc123"
                            request_found = True
                            break
                    except (json.JSONDecodeError, KeyError, AttributeError):
                        pass
                assert request_found, "stop_task control request with task_id not found"

    @pytest.mark.anyio
    async def test_stop_task_not_connected(self):
        """Test stop_task when not connected raises error."""

        client = ClaudeSDKClient()
        with pytest.raises(CLIConnectionError, match="Not connected"):
            await client.stop_task("task-abc123")

    @pytest.mark.anyio
    async def test_get_mcp_status(self):
        """Test get_mcp_status returns McpStatusResponse shape."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = AsyncMock()
            mock_transport.connect = AsyncMock()
            mock_transport.close = AsyncMock()
            mock_transport.end_input = AsyncMock()
            mock_transport.is_ready = Mock(return_value=True)
            mock_transport_class.return_value = mock_transport

            written_messages: list[str] = []

            async def mock_write(data):
                written_messages.append(data)

            mock_transport.write = AsyncMock(side_effect=mock_write)

            # Simulated mcp_status response matching McpServerStatus shape
            mcp_status_response = {
                "mcpServers": [
                    {
                        "name": "my-http-server",
                        "status": "connected",
                        "serverInfo": {
                            "name": "my-http-server",
                            "version": "1.0.0",
                        },
                        "config": {
                            "type": "http",
                            "url": "https://example.com/mcp",
                        },
                        "scope": "project",
                        "tools": [
                            {
                                "name": "greet",
                                "description": "Greet a user",
                                "annotations": {"readOnly": True},
                            },
                            {"name": "reset"},
                        ],
                    },
                    {
                        "name": "failed-server",
                        "status": "failed",
                        "error": "Connection refused",
                    },
                    {
                        "name": "proxy-server",
                        "status": "needs-auth",
                        "config": {
                            "type": "claudeai-proxy",
                            "url": "https://claude.ai/proxy",
                            "id": "proxy-123",
                        },
                    },
                ]
            }

            async def control_protocol_generator():
                last_check = 0
                timeout_counter = 0
                while timeout_counter < 200:
                    await anyio.sleep(0.01)
                    timeout_counter += 1

                    for msg_str in written_messages[last_check:]:
                        try:
                            msg = json.loads(msg_str.strip())
                            if msg.get("type") == "control_request":
                                subtype = msg.get("request", {}).get("subtype")
                                if subtype == "initialize":
                                    yield {
                                        "type": "control_response",
                                        "response": {
                                            "request_id": msg.get("request_id"),
                                            "subtype": "success",
                                            "response": {},
                                        },
                                    }
                                elif subtype == "mcp_status":
                                    yield {
                                        "type": "control_response",
                                        "response": {
                                            "request_id": msg.get("request_id"),
                                            "subtype": "success",
                                            "response": mcp_status_response,
                                        },
                                    }
                        except (json.JSONDecodeError, KeyError, AttributeError):
                            pass
                    last_check = len(written_messages)

            mock_transport.read_messages = control_protocol_generator

            async with ClaudeSDKClient() as client:
                status = await client.get_mcp_status()

                # Verify response conforms to McpStatusResponse shape
                assert "mcpServers" in status
                servers = status["mcpServers"]
                assert len(servers) == 3

                # Connected server with full info
                connected = servers[0]
                assert connected["name"] == "my-http-server"
                assert connected["status"] == "connected"
                assert connected["serverInfo"]["version"] == "1.0.0"
                assert connected["config"]["type"] == "http"
                assert connected["config"]["url"] == "https://example.com/mcp"
                assert connected["scope"] == "project"
                assert len(connected["tools"]) == 2
                assert connected["tools"][0]["name"] == "greet"
                assert connected["tools"][0]["annotations"]["readOnly"] is True
                # Tool without optional fields
                assert connected["tools"][1]["name"] == "reset"
                assert "description" not in connected["tools"][1]

                # Failed server with error
                failed = servers[1]
                assert failed["name"] == "failed-server"
                assert failed["status"] == "failed"
                assert failed["error"] == "Connection refused"

                # Server with claudeai-proxy config
                proxy = servers[2]
                assert proxy["name"] == "proxy-server"
                assert proxy["status"] == "needs-auth"
                assert proxy["config"]["type"] == "claudeai-proxy"
                assert proxy["config"]["id"] == "proxy-123"

    @pytest.mark.anyio
    async def test_get_mcp_status_not_connected(self):
        """Test get_mcp_status when not connected raises error."""

        client = ClaudeSDKClient()
        with pytest.raises(CLIConnectionError, match="Not connected"):
            await client.get_mcp_status()

    @pytest.mark.anyio
    async def test_get_context_usage(self):
        """Test get_context_usage returns ContextUsageResponse shape."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = AsyncMock()
            mock_transport.connect = AsyncMock()
            mock_transport.close = AsyncMock()
            mock_transport.end_input = AsyncMock()
            mock_transport.is_ready = Mock(return_value=True)
            mock_transport_class.return_value = mock_transport

            written_messages: list[str] = []

            async def mock_write(data):
                written_messages.append(data)

            mock_transport.write = AsyncMock(side_effect=mock_write)

            context_usage_response = {
                "categories": [
                    {"name": "System prompt", "tokens": 3200, "color": "#abc"},
                    {"name": "Messages", "tokens": 61400, "color": "#def"},
                ],
                "totalTokens": 98200,
                "maxTokens": 155000,
                "rawMaxTokens": 200000,
                "percentage": 49.1,
                "model": "claude-sonnet-4-5",
                "isAutoCompactEnabled": True,
                "memoryFiles": [
                    {"path": "CLAUDE.md", "type": "project", "tokens": 512}
                ],
                "mcpTools": [
                    {
                        "name": "search",
                        "serverName": "ref",
                        "tokens": 164,
                        "isLoaded": True,
                    }
                ],
                "agents": [{"agentType": "coder", "source": "sdk", "tokens": 299}],
                "gridRows": [],
                "apiUsage": None,
            }

            async def control_protocol_generator():
                last_check = 0
                timeout_counter = 0
                while timeout_counter < 200:
                    await anyio.sleep(0.01)
                    timeout_counter += 1

                    for msg_str in written_messages[last_check:]:
                        try:
                            msg = json.loads(msg_str.strip())
                            if msg.get("type") == "control_request":
                                subtype = msg.get("request", {}).get("subtype")
                                if subtype == "initialize":
                                    yield {
                                        "type": "control_response",
                                        "response": {
                                            "request_id": msg.get("request_id"),
                                            "subtype": "success",
                                            "response": {},
                                        },
                                    }
                                elif subtype == "get_context_usage":
                                    yield {
                                        "type": "control_response",
                                        "response": {
                                            "request_id": msg.get("request_id"),
                                            "subtype": "success",
                                            "response": context_usage_response,
                                        },
                                    }
                        except (json.JSONDecodeError, KeyError, AttributeError):
                            pass
                    last_check = len(written_messages)

            mock_transport.read_messages = control_protocol_generator

            async with ClaudeSDKClient() as client:
                usage = await client.get_context_usage()

                assert usage["totalTokens"] == 98200
                assert usage["maxTokens"] == 155000
                assert usage["percentage"] == 49.1
                assert usage["model"] == "claude-sonnet-4-5"
                assert usage["isAutoCompactEnabled"] is True
                assert len(usage["categories"]) == 2
                assert usage["categories"][0]["name"] == "System prompt"
                assert usage["categories"][0]["tokens"] == 3200
                assert usage["mcpTools"][0]["serverName"] == "ref"
                assert usage["agents"][0]["tokens"] == 299

    @pytest.mark.anyio
    async def test_get_context_usage_not_connected(self):
        """Test get_context_usage when not connected raises error."""

        client = ClaudeSDKClient()
        with pytest.raises(CLIConnectionError, match="Not connected"):
            await client.get_context_usage()

    @pytest.mark.anyio
    async def test_client_with_options(self):
        """Test client initialization with options."""

        options = ClaudeAgentOptions(
            cwd="/custom/path",
            allowed_tools=["Read", "Write"],
            system_prompt="Be helpful",
        )

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = create_mock_transport()
            mock_transport_class.return_value = mock_transport

            client = ClaudeSDKClient(options=options)
            await client.connect()

            # Verify options were passed to transport
            call_kwargs = mock_transport_class.call_args.kwargs
            assert call_kwargs["options"] is options

    @pytest.mark.anyio
    async def test_concurrent_send_receive(self):
        """Test concurrent sending and receiving messages."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = create_mock_transport()
            mock_transport_class.return_value = mock_transport

            # Mock receive to wait then yield messages with control protocol support
            async def mock_receive():
                # First handle initialization
                await anyio.sleep(0.01)
                written = mock_transport.write.call_args_list
                for call in written:
                    if call:
                        data = call[0][0]
                        try:
                            msg = json.loads(data.strip())
                            if (
                                msg.get("type") == "control_request"
                                and msg.get("request", {}).get("subtype")
                                == "initialize"
                            ):
                                yield {
                                    "type": "control_response",
                                    "response": {
                                        "request_id": msg.get("request_id"),
                                        "subtype": "success",
                                        "commands": [],
                                        "output_style": "default",
                                    },
                                }
                                break
                        except (json.JSONDecodeError, KeyError, AttributeError):
                            pass

                # Then yield the actual messages
                await anyio.sleep(0.1)
                yield {
                    "type": "assistant",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Response 1"}],
                        "model": "claude-opus-4-1-20250805",
                    },
                }
                await anyio.sleep(0.1)
                yield {
                    "type": "result",
                    "subtype": "success",
                    "duration_ms": 1000,
                    "duration_api_ms": 800,
                    "is_error": False,
                    "num_turns": 1,
                    "session_id": "test",
                    "total_cost_usd": 0.001,
                }

            mock_transport.read_messages = mock_receive

            async with ClaudeSDKClient() as client:
                received: list[Any] = []

                async def receive_one() -> None:
                    received.append(await client.receive_response().__anext__())

                async with anyio.create_task_group() as tg:
                    # Start receiving in background, then send while it waits.
                    tg.start_soon(receive_one)
                    await client.query("Question 1")

                assert len(received) == 1
                assert isinstance(received[0], AssistantMessage)


class TestQueryWithAsyncIterable:
    """Test query() function with async iterable inputs."""

    @pytest.mark.anyio
    async def test_query_with_async_iterable(self):
        """Test query with async iterable of messages."""

        async def message_stream():
            yield {"type": "user", "message": {"role": "user", "content": "First"}}
            yield {"type": "user", "message": {"role": "user", "content": "Second"}}

        # Create a simple test script that validates stdin and outputs a result
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            test_script = f.name
            f.write("""#!/usr/bin/env python3
import sys
import json

# Read stdin messages
stdin_messages = []
while True:
    line = sys.stdin.readline()
    if not line:
        break

    try:
        msg = json.loads(line.strip())
        # Handle control requests
        if msg.get("type") == "control_request":
            request_id = msg.get("request_id")
            request = msg.get("request", {})

            # Send control response for initialize
            if request.get("subtype") == "initialize":
                response = {
                    "type": "control_response",
                    "response": {
                        "subtype": "success",
                        "request_id": request_id,
                        "response": {
                            "commands": [],
                            "output_style": "default"
                        }
                    }
                }
                print(json.dumps(response))
                sys.stdout.flush()
        else:
            stdin_messages.append(line.strip())
    except:
        stdin_messages.append(line.strip())

# Verify we got 2 user messages
assert len(stdin_messages) == 2
assert '"First"' in stdin_messages[0]
assert '"Second"' in stdin_messages[1]

# Output a valid result
print('{"type": "result", "subtype": "success", "duration_ms": 100, "duration_api_ms": 50, "is_error": false, "num_turns": 1, "session_id": "test", "total_cost_usd": 0.001}')
""")

        # Make script executable (Unix-style systems)
        if sys.platform != "win32":
            Path(test_script).chmod(0o755)

        try:
            # Mock _find_cli to return the test script path directly
            with patch.object(
                SubprocessCLITransport, "_find_cli", return_value=test_script
            ):
                # Mock _build_command to properly execute Python script
                original_build_command = SubprocessCLITransport._build_command

                def mock_build_command(self):
                    # Get original command
                    cmd = original_build_command(self)
                    # On Windows, we need to use python interpreter to run the script
                    if sys.platform == "win32":
                        # Replace first element with python interpreter and script
                        cmd[0:1] = [sys.executable, test_script]
                    else:
                        # On Unix, just use the script directly
                        cmd[0] = test_script
                    return cmd

                with patch.object(
                    SubprocessCLITransport, "_build_command", mock_build_command
                ):
                    # Run query with async iterable
                    messages = []
                    async for msg in query(prompt=message_stream()):
                        messages.append(msg)

                    # Should get the result message
                    assert len(messages) == 1
                    assert isinstance(messages[0], ResultMessage)
                    assert messages[0].subtype == "success"
        finally:
            # Clean up
            Path(test_script).unlink()


class TestClaudeSDKClientEdgeCases:
    """Test edge cases and error scenarios."""

    @pytest.mark.anyio
    async def test_receive_messages_not_connected(self):
        """Test receiving messages when not connected."""

        client = ClaudeSDKClient()
        with pytest.raises(CLIConnectionError, match="Not connected"):
            async for _ in client.receive_messages():
                pass

    @pytest.mark.anyio
    async def test_receive_response_not_connected(self):
        """Test receive_response when not connected."""

        client = ClaudeSDKClient()
        with pytest.raises(CLIConnectionError, match="Not connected"):
            async for _ in client.receive_response():
                pass

    @pytest.mark.anyio
    async def test_double_connect(self):
        """Test connecting twice."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            # Create a new mock transport for each call
            mock_transport_class.side_effect = [
                create_mock_transport(),
                create_mock_transport(),
            ]

            client = ClaudeSDKClient()
            await client.connect()
            # Second connect should create new transport
            await client.connect()

            # Should have been called twice
            assert mock_transport_class.call_count == 2

    @pytest.mark.anyio
    async def test_disconnect_without_connect(self):
        """Test disconnecting without connecting first."""

        client = ClaudeSDKClient()
        # Should not raise error
        await client.disconnect()

    @pytest.mark.anyio
    async def test_context_manager_with_exception(self):
        """Test context manager cleans up on exception."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = create_mock_transport()
            mock_transport_class.return_value = mock_transport

            with pytest.raises(ValueError):
                async with ClaudeSDKClient():
                    raise ValueError("Test error")

            # Disconnect should still be called
            mock_transport.close.assert_called_once()

    @pytest.mark.anyio
    async def test_receive_response_list_comprehension(self):
        """Test collecting messages with list comprehension as shown in examples."""

        with patch(
            "claude_agent_sdk._internal.transport.subprocess_cli.SubprocessCLITransport"
        ) as mock_transport_class:
            mock_transport = create_mock_transport()
            mock_transport_class.return_value = mock_transport

            # Mock the message stream with control protocol support
            async def mock_receive():
                # First handle initialization
                await anyio.sleep(0.01)
                written = mock_transport.write.call_args_list
                for call in written:
                    if call:
                        data = call[0][0]
                        try:
                            msg = json.loads(data.strip())
                            if (
                                msg.get("type") == "control_request"
                                and msg.get("request", {}).get("subtype")
                                == "initialize"
                            ):
                                yield {
                                    "type": "control_response",
                                    "response": {
                                        "request_id": msg.get("request_id"),
                                        "subtype": "success",
                                        "commands": [],
                                        "output_style": "default",
                                    },
                                }
                                break
                        except (json.JSONDecodeError, KeyError, AttributeError):
                            pass

                # Then yield the actual messages
                yield {
                    "type": "assistant",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Hello"}],
                        "model": "claude-opus-4-1-20250805",
                    },
                }
                yield {
                    "type": "assistant",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "World"}],
                        "model": "claude-opus-4-1-20250805",
                    },
                }
                yield {
                    "type": "result",
                    "subtype": "success",
                    "duration_ms": 1000,
                    "duration_api_ms": 800,
                    "is_error": False,
                    "num_turns": 1,
                    "session_id": "test",
                    "total_cost_usd": 0.001,
                }

            mock_transport.read_messages = mock_receive

            async with ClaudeSDKClient() as client:
                # Test list comprehension pattern from docstring
                messages = [msg async for msg in client.receive_response()]

                assert len(messages) == 3
                assert all(
                    isinstance(msg, AssistantMessage | ResultMessage)
                    for msg in messages
                )
                assert isinstance(messages[-1], ResultMessage)
