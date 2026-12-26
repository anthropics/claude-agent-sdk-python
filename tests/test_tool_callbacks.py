"""Tests for tool permission callbacks and hook callbacks."""

import json
from typing import Any

import pytest

from claude_agent_sdk import (
    ClaudeAgentOptions,
    HookContext,
    HookInput,
    HookJSONOutput,
    HookMatcher,
    PermissionResultAllow,
    PermissionResultDeny,
    ToolPermissionContext,
)
from claude_agent_sdk._internal.query import Query
from claude_agent_sdk._internal.transport import Transport


class MockTransport(Transport):
    """Mock transport for testing."""

    def __init__(self):
        self.written_messages = []
        self.messages_to_read = []
        self._connected = False

    async def connect(self) -> None:
        self._connected = True

    async def close(self) -> None:
        self._connected = False

    async def write(self, data: str) -> None:
        self.written_messages.append(data)

    async def end_input(self) -> None:
        pass

    def read_messages(self):
        async def _read():
            for msg in self.messages_to_read:
                yield msg

        return _read()

    def is_ready(self) -> bool:
        return self._connected


class TestToolPermissionCallbacks:
    """Test tool permission callback functionality."""

    @pytest.mark.anyio
    async def test_permission_callback_allow(self):
        """Test callback that allows tool execution."""
        callback_invoked = False

        async def allow_callback(
            tool_name: str, input_data: dict, context: ToolPermissionContext
        ) -> PermissionResultAllow:
            nonlocal callback_invoked
            callback_invoked = True
            assert tool_name == "TestTool"
            assert input_data == {"param": "value"}
            return PermissionResultAllow()

        transport = MockTransport()
        query = Query(
            transport=transport,
            is_streaming_mode=True,
            can_use_tool=allow_callback,
            hooks=None,
        )

        # Simulate control request
        request = {
            "type": "control_request",
            "request_id": "test-1",
            "request": {
                "subtype": "can_use_tool",
                "tool_name": "TestTool",
                "input": {"param": "value"},
                "permission_suggestions": [],
            },
        }

        await query._handle_control_request(request)

        # Check callback was invoked
        assert callback_invoked

        # Check response was sent
        assert len(transport.written_messages) == 1
        response = transport.written_messages[0]
        assert '"behavior": "allow"' in response

    @pytest.mark.anyio
    async def test_permission_callback_suggestions_roundtrip(self):
        """Suggestions arrive as PermissionUpdate instances and can be echoed back."""
        from claude_agent_sdk.types import PermissionUpdate

        seen_suggestions: list[Any] = []

        async def always_allow(
            tool_name: str, input_data: dict, context: ToolPermissionContext
        ) -> PermissionResultAllow:
            seen_suggestions.extend(context.suggestions)
            persist = [
                s for s in context.suggestions if s.destination == "localSettings"
            ]
            return PermissionResultAllow(updated_permissions=persist)

        transport = MockTransport()
        query = Query(
            transport=transport,
            is_streaming_mode=True,
            can_use_tool=always_allow,
            hooks=None,
        )

        wire_suggestion = {
            "type": "addRules",
            "destination": "localSettings",
            "behavior": "allow",
            "rules": [{"toolName": "Bash", "ruleContent": "git status"}],
        }
        request = {
            "type": "control_request",
            "request_id": "test-roundtrip",
            "request": {
                "subtype": "can_use_tool",
                "tool_name": "Bash",
                "input": {"command": "git status"},
                "permission_suggestions": [wire_suggestion],
            },
        }

        await query._handle_control_request(request)

        assert len(seen_suggestions) == 1
        assert isinstance(seen_suggestions[0], PermissionUpdate)
        assert seen_suggestions[0].destination == "localSettings"

        assert len(transport.written_messages) == 1
        response = json.loads(transport.written_messages[0])
        sent = response["response"]["response"]["updatedPermissions"]
        assert sent == [wire_suggestion]

    @pytest.mark.anyio
    async def test_permission_callback_echoes_whole_tool_suggestion(self):
        """A suggestion without ruleContent goes back without it, not as null.

        Claude Code rejects a null ruleContent and then ignores every update in
        the response.
        """

        async def accept_suggestions(
            tool_name: str, input_data: dict, context: ToolPermissionContext
        ) -> PermissionResultAllow:
            return PermissionResultAllow(updated_permissions=context.suggestions)

        transport = MockTransport()
        query = Query(
            transport=transport,
            is_streaming_mode=True,
            can_use_tool=accept_suggestions,
            hooks=None,
        )

        wire_suggestions = [
            {
                "type": "addRules",
                "destination": "localSettings",
                "behavior": "allow",
                "rules": [{"toolName": "WebSearch"}],
            },
            {
                "type": "addRules",
                "destination": "session",
                "behavior": "allow",
                "rules": [{"toolName": "Bash", "ruleContent": "git status"}],
            },
            {"type": "setMode", "mode": "acceptEdits", "destination": "session"},
        ]
        request = {
            "type": "control_request",
            "request_id": "test-whole-tool",
            "request": {
                "subtype": "can_use_tool",
                "tool_name": "WebSearch",
                "input": {"query": "weather"},
                "permission_suggestions": wire_suggestions,
            },
        }

        await query._handle_control_request(request)

        assert len(transport.written_messages) == 1
        response = json.loads(transport.written_messages[0])
        assert response["response"]["subtype"] == "success"
        sent = response["response"]["response"]["updatedPermissions"]
        assert sent == wire_suggestions

    @pytest.mark.anyio
    async def test_permission_callback_sends_no_updates_if_one_is_malformed(
        self, caplog
    ):
        """If one update lacks a required field, none are sent; the allow stands.

        The malformed one may be a restriction the others depend on.
        """
        from claude_agent_sdk.types import PermissionRuleValue, PermissionUpdate

        async def allow_with_updates(
            tool_name: str, input_data: dict, context: ToolPermissionContext
        ) -> PermissionResultAllow:
            return PermissionResultAllow(
                updated_permissions=[
                    PermissionUpdate(
                        type="addRules",
                        rules=[PermissionRuleValue(tool_name="Read")],
                        behavior="allow",
                        destination="session",
                    ),
                    PermissionUpdate(
                        type="addRules",
                        rules=[
                            PermissionRuleValue(tool_name="Bash", rule_content="ls")
                        ],
                    ),
                    PermissionUpdate(type="setMode", mode="acceptEdits"),
                ]
            )

        transport = MockTransport()
        query = Query(
            transport=transport,
            is_streaming_mode=True,
            can_use_tool=allow_with_updates,
            hooks=None,
        )
        request = {
            "type": "control_request",
            "request_id": "test-malformed-update",
            "request": {
                "subtype": "can_use_tool",
                "tool_name": "Read",
                "input": {"file_path": "/tmp/x"},
                "permission_suggestions": [],
            },
        }

        with caplog.at_level(
            "WARNING", logger="claude_agent_sdk._internal.permissions"
        ):
            await query._handle_control_request(request)

        assert len(transport.written_messages) == 1
        response = json.loads(transport.written_messages[0])
        assert response["response"]["subtype"] == "success"
        assert response["response"]["response"]["behavior"] == "allow"
        assert "updatedPermissions" not in response["response"]["response"]
        assert "updated_permissions[1] cannot be sent" in caplog.text
        assert "has no behavior" in caplog.text

    @pytest.mark.anyio
    async def test_permission_callback_deny(self):
        """Test callback that denies tool execution."""

        async def deny_callback(
            tool_name: str, input_data: dict, context: ToolPermissionContext
        ) -> PermissionResultDeny:
            return PermissionResultDeny(message="Security policy violation")

        transport = MockTransport()
        query = Query(
            transport=transport,
            is_streaming_mode=True,
            can_use_tool=deny_callback,
            hooks=None,
        )

        request = {
            "type": "control_request",
            "request_id": "test-2",
            "request": {
                "subtype": "can_use_tool",
                "tool_name": "DangerousTool",
                "input": {"command": "rm -rf /"},
                "permission_suggestions": [],
            },
        }

        await query._handle_control_request(request)

        # Check response
        assert len(transport.written_messages) == 1
        response = transport.written_messages[0]
        assert '"behavior": "deny"' in response
        assert '"message": "Security policy violation"' in response

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        ("result", "expected"),
        [
            pytest.param(
                PermissionResultDeny(),
                {
                    "behavior": "deny",
                    "message": "Permission to use DangerousTool has been denied.",
                },
                id="no-message",
            ),
            pytest.param(
                PermissionResultDeny(message=""),
                {
                    "behavior": "deny",
                    "message": "Permission to use DangerousTool has been denied.",
                },
                id="empty-message",
            ),
            pytest.param(
                PermissionResultDeny(message=" \n"),
                {
                    "behavior": "deny",
                    "message": "Permission to use DangerousTool has been denied.",
                },
                id="whitespace-message",
            ),
            pytest.param(
                PermissionResultDeny(message="Not on this branch"),
                {"behavior": "deny", "message": "Not on this branch"},
                id="own-message",
            ),
            pytest.param(
                PermissionResultDeny(interrupt=True),
                {
                    "behavior": "deny",
                    "message": "Permission to use DangerousTool has been denied.",
                    "interrupt": True,
                },
                id="interrupt-no-message",
            ),
            pytest.param(
                PermissionResultDeny(message="Stop here", interrupt=True),
                {"behavior": "deny", "message": "Stop here", "interrupt": True},
                id="interrupt-own-message",
            ),
        ],
    )
    async def test_permission_callback_deny_never_sends_empty_message(
        self, result: PermissionResultDeny, expected: dict[str, Any]
    ):
        async def deny_callback(
            tool_name: str, input_data: dict, context: ToolPermissionContext
        ) -> PermissionResultDeny:
            return result

        transport = MockTransport()
        query = Query(
            transport=transport,
            is_streaming_mode=True,
            can_use_tool=deny_callback,
            hooks=None,
        )

        request = {
            "type": "control_request",
            "request_id": "test-deny-message",
            "request": {
                "subtype": "can_use_tool",
                "tool_name": "DangerousTool",
                "input": {"command": "rm -rf /"},
                "permission_suggestions": [],
            },
        }

        await query._handle_control_request(request)

        assert len(transport.written_messages) == 1
        sent = json.loads(transport.written_messages[0])
        assert sent["response"]["subtype"] == "success"
        assert sent["response"]["response"] == expected

    @pytest.mark.anyio
    async def test_permission_callback_input_modification(self):
        """Test callback that modifies tool input."""

        async def modify_callback(
            tool_name: str, input_data: dict, context: ToolPermissionContext
        ) -> PermissionResultAllow:
            # Modify the input to add safety flag
            modified_input = input_data.copy()
            modified_input["safe_mode"] = True
            return PermissionResultAllow(updated_input=modified_input)

        transport = MockTransport()
        query = Query(
            transport=transport,
            is_streaming_mode=True,
            can_use_tool=modify_callback,
            hooks=None,
        )

        request = {
            "type": "control_request",
            "request_id": "test-3",
            "request": {
                "subtype": "can_use_tool",
                "tool_name": "WriteTool",
                "input": {"file_path": "/etc/passwd"},
                "permission_suggestions": [],
            },
        }

        await query._handle_control_request(request)

        # Check response includes modified input
        assert len(transport.written_messages) == 1
        response = transport.written_messages[0]
        assert '"behavior": "allow"' in response
        assert '"safe_mode": true' in response

    @pytest.mark.anyio
    async def test_permission_callback_receives_tool_use_id(self):
        """Test that tool_use_id and agent_id are passed through to the context."""
        received_context = None

        async def capture_callback(
            tool_name: str, input_data: dict, context: ToolPermissionContext
        ) -> PermissionResultAllow:
            nonlocal received_context
            received_context = context
            return PermissionResultAllow()

        transport = MockTransport()
        query = Query(
            transport=transport,
            is_streaming_mode=True,
            can_use_tool=capture_callback,
            hooks=None,
        )

        request = {
            "type": "control_request",
            "request_id": "test-toolid",
            "request": {
                "subtype": "can_use_tool",
                "tool_name": "TestTool",
                "input": {},
                "permission_suggestions": [],
                "tool_use_id": "toolu_01ABC123",
                "agent_id": "agent-456",
            },
        }

        await query._handle_control_request(request)

        assert received_context is not None
        assert received_context.tool_use_id == "toolu_01ABC123"
        assert received_context.agent_id == "agent-456"

    @pytest.mark.anyio
    async def test_permission_callback_missing_agent_id(self):
        """Test that agent_id defaults to None when not sent (top-level agent)."""
        received_context = None

        async def capture_callback(
            tool_name: str, input_data: dict, context: ToolPermissionContext
        ) -> PermissionResultAllow:
            nonlocal received_context
            received_context = context
            return PermissionResultAllow()

        transport = MockTransport()
        query = Query(
            transport=transport,
            is_streaming_mode=True,
            can_use_tool=capture_callback,
            hooks=None,
        )

        request = {
            "type": "control_request",
            "request_id": "test-noagent",
            "request": {
                "subtype": "can_use_tool",
                "tool_name": "TestTool",
                "input": {},
                "permission_suggestions": [],
                "tool_use_id": "toolu_01XYZ789",
            },
        }

        await query._handle_control_request(request)

        assert received_context is not None
        assert received_context.tool_use_id == "toolu_01XYZ789"
        assert received_context.agent_id is None

    @pytest.mark.anyio
    async def test_permission_callback_receives_decision_reason(self):
        """Test that decision_reason and permission-display fields are forwarded
        to the context (TS SDK parity, #816)."""
        received_context = None

        async def capture_callback(
            tool_name: str, input_data: dict, context: ToolPermissionContext
        ) -> PermissionResultAllow:
            nonlocal received_context
            received_context = context
            return PermissionResultAllow()

        transport = MockTransport()
        query = Query(
            transport=transport,
            is_streaming_mode=True,
            can_use_tool=capture_callback,
            hooks=None,
        )

        request = {
            "type": "control_request",
            "request_id": "test-reason",
            "request": {
                "subtype": "can_use_tool",
                "tool_name": "Bash",
                "input": {"command": "rm -rf /tmp/x"},
                "permission_suggestions": [],
                "tool_use_id": "toolu_01DEF456",
                "blocked_path": "/tmp/x",
                "decision_reason": "PreToolUse hook flagged this as destructive",
                "title": "Claude wants to run a Bash command",
                "display_name": "Bash",
                "description": "rm -rf /tmp/x",
            },
        }

        await query._handle_control_request(request)

        assert received_context is not None
        assert received_context.blocked_path == "/tmp/x"
        assert (
            received_context.decision_reason
            == "PreToolUse hook flagged this as destructive"
        )
        assert received_context.title == "Claude wants to run a Bash command"
        assert received_context.display_name == "Bash"
        assert received_context.description == "rm -rf /tmp/x"

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        ("wire_fields", "expected"),
        [
            ({"auto_mode_unchecked": True}, True),
            ({}, False),
            ({"auto_mode_unchecked": None}, False),
            ({"auto_mode_unchecked": "true"}, False),
        ],
    )
    async def test_permission_callback_receives_auto_mode_unchecked(
        self, wire_fields: dict, expected: bool
    ):
        """auto_mode_unchecked reaches the context, and is False unless the CLI
        sends true."""
        received_context = None

        async def capture_callback(
            tool_name: str, input_data: dict, context: ToolPermissionContext
        ) -> PermissionResultAllow:
            nonlocal received_context
            received_context = context
            return PermissionResultAllow()

        query = Query(
            transport=MockTransport(),
            is_streaming_mode=True,
            can_use_tool=capture_callback,
            hooks=None,
        )

        await query._handle_control_request(
            {
                "type": "control_request",
                "request_id": "test-unchecked",
                "request": {
                    "subtype": "can_use_tool",
                    "tool_name": "Bash",
                    "input": {"command": "ls"},
                    "permission_suggestions": [],
                    "tool_use_id": "toolu_01GHI789",
                    **wire_fields,
                },
            }
        )

        assert received_context is not None
        assert received_context.auto_mode_unchecked is expected

    @pytest.mark.anyio
    @pytest.mark.parametrize("source", ["sdk", "project", "future-config-source", None])
    async def test_permission_callback_can_decide_on_mcp_source(self, source):
        """The same tool name can be trusted differently based on provenance."""
        received_context = None

        async def source_policy(tool_name, input_data, context):
            nonlocal received_context
            received_context = context
            if context.mcp_server and context.mcp_server["source"] == "sdk":
                return PermissionResultAllow()
            return PermissionResultDeny(message="Only host-registered MCP servers")

        transport = MockTransport()
        query = Query(transport, True, can_use_tool=source_policy)
        permission_request = {
            "subtype": "can_use_tool",
            "tool_name": "mcp__srv__read",
            "input": {"path": "public.txt"},
            "tool_use_id": "toolu_mcp",
        }
        if source is not None:
            permission_request["mcp_server"] = {"name": "srv", "source": source}

        await query._handle_control_request(
            {
                "type": "control_request",
                "request_id": "mcp-source",
                "request": permission_request,
            }
        )

        assert received_context is not None
        assert received_context.mcp_server == permission_request.get("mcp_server")
        response = json.loads(transport.written_messages[0])["response"]
        assert response["subtype"] == "success"
        assert response["response"]["behavior"] == (
            "allow" if source == "sdk" else "deny"
        )

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        "metadata",
        [
            {"default_to_no": True},
            {"suppress_always_allow_rule": True},
            {"classifier_approvable": True},
            {"requires_user_interaction": True},
            {
                "auto_mode_unchecked": True,
                "default_to_no": False,
                "suppress_always_allow_rule": False,
                "classifier_approvable": False,
                "requires_user_interaction": False,
                "decision_reason_type": "subcommandResults",
                "matched_ask_rule": {
                    "source": "projectSettings",
                    "tool_name": "Bash",
                    "rule_content": "git *",
                },
            },
            {"matched_ask_rule": {"source": "userSettings", "tool_name": "Bash"}},
            {},
        ],
    )
    async def test_permission_callback_receives_decision_metadata(self, metadata):
        """Optional metadata preserves both explicit false and older CLI omissions."""
        received_context = None

        async def capture_callback(tool_name, input_data, context):
            nonlocal received_context
            received_context = context
            return PermissionResultAllow()

        transport = MockTransport()
        query = Query(transport, True, can_use_tool=capture_callback)

        await query._handle_control_request(
            {
                "type": "control_request",
                "request_id": "decision-metadata",
                "request": {
                    "subtype": "can_use_tool",
                    "tool_name": "Bash",
                    "input": {"command": "git status"},
                    "tool_use_id": "toolu_metadata",
                    **metadata,
                },
            }
        )

        assert received_context is not None
        assert received_context.auto_mode_unchecked is metadata.get(
            "auto_mode_unchecked", False
        )
        assert received_context.default_to_no is metadata.get("default_to_no")
        assert received_context.suppress_always_allow_rule is metadata.get(
            "suppress_always_allow_rule"
        )
        assert received_context.classifier_approvable is metadata.get(
            "classifier_approvable"
        )
        assert received_context.requires_user_interaction is metadata.get(
            "requires_user_interaction"
        )
        assert received_context.decision_reason_type == metadata.get(
            "decision_reason_type"
        )
        assert received_context.matched_ask_rule == metadata.get("matched_ask_rule")
        response = json.loads(transport.written_messages[0])["response"]
        assert response["subtype"] == "success"
        assert response["response"] == {
            "behavior": "allow",
            "updatedInput": {"command": "git status"},
        }

    @pytest.mark.anyio
    async def test_callback_exception_handling(self):
        """Test that callback exceptions are properly handled."""

        async def error_callback(
            tool_name: str, input_data: dict, context: ToolPermissionContext
        ) -> PermissionResultAllow:
            raise ValueError("Callback error")

        transport = MockTransport()
        query = Query(
            transport=transport,
            is_streaming_mode=True,
            can_use_tool=error_callback,
            hooks=None,
        )

        request = {
            "type": "control_request",
            "request_id": "test-5",
            "request": {
                "subtype": "can_use_tool",
                "tool_name": "TestTool",
                "input": {},
                "permission_suggestions": [],
            },
        }

        await query._handle_control_request(request)

        # Check error response was sent
        assert len(transport.written_messages) == 1
        response = transport.written_messages[0]
        assert '"subtype": "error"' in response
        assert "Callback error" in response


class TestHookCallbacks:
    """Test hook callback functionality."""

    @pytest.mark.anyio
    async def test_hook_execution(self):
        """Test that hooks are called at appropriate times."""
        hook_calls = []

        async def test_hook(
            input_data: HookInput, tool_use_id: str | None, context: HookContext
        ) -> dict:
            hook_calls.append({"input": input_data, "tool_use_id": tool_use_id})
            return {"processed": True}

        transport = MockTransport()

        # Create hooks configuration
        hooks = {
            "tool_use_start": [{"matcher": {"tool": "TestTool"}, "hooks": [test_hook]}]
        }

        query = Query(
            transport=transport, is_streaming_mode=True, can_use_tool=None, hooks=hooks
        )

        # Manually register the hook callback to avoid needing the full initialize flow
        callback_id = "test_hook_0"
        query.hook_callbacks[callback_id] = test_hook

        # Simulate hook callback request
        request = {
            "type": "control_request",
            "request_id": "test-hook-1",
            "request": {
                "subtype": "hook_callback",
                "callback_id": callback_id,
                "input": {"test": "data"},
                "tool_use_id": "tool-123",
            },
        }

        await query._handle_control_request(request)

        # Check hook was called
        assert len(hook_calls) == 1
        assert hook_calls[0]["input"] == {"test": "data"}
        assert hook_calls[0]["tool_use_id"] == "tool-123"

        # Check response
        assert len(transport.written_messages) > 0
        last_response = transport.written_messages[-1]
        assert '"processed": true' in last_response

    @pytest.mark.anyio
    async def test_hook_output_fields(self):
        """Test that all SyncHookJSONOutput fields are properly handled."""

        # Test all SyncHookJSONOutput fields together
        async def comprehensive_hook(
            input_data: HookInput, tool_use_id: str | None, context: HookContext
        ) -> HookJSONOutput:
            return {
                # Control fields
                "continue_": True,
                "suppressOutput": False,
                "stopReason": "Test stop reason",
                # Decision fields
                "decision": "block",
                "systemMessage": "Test system message",
                "reason": "Test reason for blocking",
                # Hook-specific output with all PreToolUse fields
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": "Security policy violation",
                    "updatedInput": {"modified": "input"},
                },
            }

        transport = MockTransport()
        hooks = {
            "PreToolUse": [
                {"matcher": {"tool": "TestTool"}, "hooks": [comprehensive_hook]}
            ]
        }

        query = Query(
            transport=transport, is_streaming_mode=True, can_use_tool=None, hooks=hooks
        )

        callback_id = "test_comprehensive_hook"
        query.hook_callbacks[callback_id] = comprehensive_hook

        request = {
            "type": "control_request",
            "request_id": "test-comprehensive",
            "request": {
                "subtype": "hook_callback",
                "callback_id": callback_id,
                "input": {"test": "data"},
                "tool_use_id": "tool-456",
            },
        }

        await query._handle_control_request(request)

        # Check response contains all the fields
        assert len(transport.written_messages) > 0
        last_response = transport.written_messages[-1]

        # Parse the JSON response
        response_data = json.loads(last_response)
        # The hook result is nested at response.response
        result = response_data["response"]["response"]

        # Verify control fields are present and converted to CLI format
        assert result.get("continue") is True, (
            "continue_ should be converted to continue"
        )
        assert "continue_" not in result, "continue_ should not appear in CLI output"
        assert result.get("suppressOutput") is False
        assert result.get("stopReason") == "Test stop reason"

        # Verify decision fields are present
        assert result.get("decision") == "block"
        assert result.get("reason") == "Test reason for blocking"
        assert result.get("systemMessage") == "Test system message"

        # Verify hook-specific output is present
        hook_output = result.get("hookSpecificOutput", {})
        assert hook_output.get("hookEventName") == "PreToolUse"
        assert hook_output.get("permissionDecision") == "deny"
        assert (
            hook_output.get("permissionDecisionReason") == "Security policy violation"
        )
        assert "updatedInput" in hook_output

    @pytest.mark.anyio
    async def test_async_hook_output(self):
        """Test AsyncHookJSONOutput type with proper async fields."""

        async def async_hook(
            input_data: HookInput, tool_use_id: str | None, context: HookContext
        ) -> HookJSONOutput:
            # Test that async hooks properly use async_ and asyncTimeout fields
            return {
                "async_": True,
                "asyncTimeout": 5000,
            }

        transport = MockTransport()
        hooks = {"PreToolUse": [{"matcher": None, "hooks": [async_hook]}]}

        query = Query(
            transport=transport, is_streaming_mode=True, can_use_tool=None, hooks=hooks
        )

        callback_id = "test_async_hook"
        query.hook_callbacks[callback_id] = async_hook

        request = {
            "type": "control_request",
            "request_id": "test-async",
            "request": {
                "subtype": "hook_callback",
                "callback_id": callback_id,
                "input": {"test": "async_data"},
                "tool_use_id": None,
            },
        }

        await query._handle_control_request(request)

        # Check response contains async fields
        assert len(transport.written_messages) > 0
        last_response = transport.written_messages[-1]

        # Parse the JSON response
        response_data = json.loads(last_response)
        # The hook result is nested at response.response
        result = response_data["response"]["response"]

        # The SDK should convert async_ to "async" for CLI compatibility
        assert result.get("async") is True, "async_ should be converted to async"
        assert "async_" not in result, "async_ should not appear in CLI output"
        assert result.get("asyncTimeout") == 5000

    @pytest.mark.anyio
    async def test_field_name_conversion(self):
        """Test that Python-safe field names (async_, continue_) are converted to CLI format (async, continue)."""

        async def conversion_test_hook(
            input_data: HookInput, tool_use_id: str | None, context: HookContext
        ) -> HookJSONOutput:
            # Return both async_ and continue_ to test conversion
            return {
                "async_": True,
                "asyncTimeout": 10000,
                "continue_": False,
                "stopReason": "Testing field conversion",
                "systemMessage": "Fields should be converted",
            }

        transport = MockTransport()
        hooks = {"PreToolUse": [{"matcher": None, "hooks": [conversion_test_hook]}]}

        query = Query(
            transport=transport, is_streaming_mode=True, can_use_tool=None, hooks=hooks
        )

        callback_id = "test_conversion"
        query.hook_callbacks[callback_id] = conversion_test_hook

        request = {
            "type": "control_request",
            "request_id": "test-conversion",
            "request": {
                "subtype": "hook_callback",
                "callback_id": callback_id,
                "input": {"test": "data"},
                "tool_use_id": None,
            },
        }

        await query._handle_control_request(request)

        # Check response has converted field names
        assert len(transport.written_messages) > 0
        last_response = transport.written_messages[-1]

        response_data = json.loads(last_response)
        result = response_data["response"]["response"]

        # Verify async_ was converted to async
        assert result.get("async") is True, "async_ should be converted to async"
        assert "async_" not in result, "async_ should not appear in output"

        # Verify continue_ was converted to continue
        assert result.get("continue") is False, (
            "continue_ should be converted to continue"
        )
        assert "continue_" not in result, "continue_ should not appear in output"

        # Verify other fields are unchanged
        assert result.get("asyncTimeout") == 10000
        assert result.get("stopReason") == "Testing field conversion"
        assert result.get("systemMessage") == "Fields should be converted"

    @pytest.mark.parametrize(
        "outcome",
        [RuntimeError("policy service down"), None, "deny", ["deny"]],
        ids=["raises", "returns_none", "returns_str", "returns_list"],
    )
    @pytest.mark.anyio
    async def test_failed_hook_sends_error_response(self, outcome):
        """A hook that fails must answer with an error frame, never success.

        HookMatcher(on_failure="block") relies on this: the CLI only blocks on
        an error reply, so a success here would let the action run.
        """

        async def failing_hook(input_data, tool_use_id, context):
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        transport = MockTransport()
        query = Query(
            transport=transport, is_streaming_mode=True, can_use_tool=None, hooks=None
        )
        query.hook_callbacks["failing"] = failing_hook

        await query._handle_control_request(
            {
                "type": "control_request",
                "request_id": "test-failed-hook",
                "request": {
                    "subtype": "hook_callback",
                    "callback_id": "failing",
                    "input": {"test": "data"},
                    "tool_use_id": None,
                },
            }
        )

        response = json.loads(transport.written_messages[-1])["response"]
        assert response["subtype"] == "error"
        assert response["request_id"] == "test-failed-hook"


class TestClaudeAgentOptionsIntegration:
    """Test that callbacks work through ClaudeAgentOptions."""

    def test_options_with_callbacks(self):
        """Test creating options with callbacks."""

        async def my_callback(
            tool_name: str, input_data: dict, context: ToolPermissionContext
        ) -> PermissionResultAllow:
            return PermissionResultAllow()

        async def my_hook(
            input_data: HookInput, tool_use_id: str | None, context: HookContext
        ) -> dict:
            return {}

        options = ClaudeAgentOptions(
            can_use_tool=my_callback,
            hooks={
                "tool_use_start": [
                    HookMatcher(matcher={"tool": "Bash"}, hooks=[my_hook])
                ]
            },
        )

        assert options.can_use_tool == my_callback
        assert "tool_use_start" in options.hooks
        assert len(options.hooks["tool_use_start"]) == 1
        assert options.hooks["tool_use_start"][0].hooks[0] == my_hook


class TestHookEventCallbacks:
    """Test hook callbacks for all hook event types."""

    @pytest.mark.anyio
    async def test_notification_hook_callback(self):
        """Test that a Notification hook callback receives correct input and returns output."""
        hook_calls: list[dict[str, Any]] = []

        async def notification_hook(
            input_data: HookInput, tool_use_id: str | None, context: HookContext
        ) -> HookJSONOutput:
            hook_calls.append({"input": input_data, "tool_use_id": tool_use_id})
            return {
                "hookSpecificOutput": {
                    "hookEventName": "Notification",
                    "additionalContext": "Notification processed",
                }
            }

        transport = MockTransport()
        query = Query(
            transport=transport, is_streaming_mode=True, can_use_tool=None, hooks={}
        )

        callback_id = "test_notification_hook"
        query.hook_callbacks[callback_id] = notification_hook

        request = {
            "type": "control_request",
            "request_id": "test-notification",
            "request": {
                "subtype": "hook_callback",
                "callback_id": callback_id,
                "input": {
                    "session_id": "sess-1",
                    "transcript_path": "/tmp/t",
                    "cwd": "/home",
                    "hook_event_name": "Notification",
                    "message": "Task completed",
                    "notification_type": "info",
                },
                "tool_use_id": None,
            },
        }

        await query._handle_control_request(request)

        assert len(hook_calls) == 1
        assert hook_calls[0]["input"]["hook_event_name"] == "Notification"
        assert hook_calls[0]["input"]["message"] == "Task completed"

        response_data = json.loads(transport.written_messages[-1])
        result = response_data["response"]["response"]
        assert result["hookSpecificOutput"]["hookEventName"] == "Notification"
        assert (
            result["hookSpecificOutput"]["additionalContext"]
            == "Notification processed"
        )

    @pytest.mark.anyio
    async def test_permission_request_hook_callback(self):
        """Test that a PermissionRequest hook callback returns a decision."""

        async def permission_request_hook(
            input_data: HookInput, tool_use_id: str | None, context: HookContext
        ) -> HookJSONOutput:
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PermissionRequest",
                    "decision": {"type": "allow"},
                }
            }

        transport = MockTransport()
        query = Query(
            transport=transport, is_streaming_mode=True, can_use_tool=None, hooks={}
        )

        callback_id = "test_permission_request_hook"
        query.hook_callbacks[callback_id] = permission_request_hook

        request = {
            "type": "control_request",
            "request_id": "test-perm-req",
            "request": {
                "subtype": "hook_callback",
                "callback_id": callback_id,
                "input": {
                    "session_id": "sess-1",
                    "transcript_path": "/tmp/t",
                    "cwd": "/home",
                    "hook_event_name": "PermissionRequest",
                    "tool_name": "Bash",
                    "tool_input": {"command": "ls"},
                },
                "tool_use_id": None,
            },
        }

        await query._handle_control_request(request)

        response_data = json.loads(transport.written_messages[-1])
        result = response_data["response"]["response"]
        assert result["hookSpecificOutput"]["hookEventName"] == "PermissionRequest"
        assert result["hookSpecificOutput"]["decision"] == {"type": "allow"}

    @pytest.mark.anyio
    async def test_subagent_start_hook_callback(self):
        """Test that a SubagentStart hook callback works correctly."""

        async def subagent_start_hook(
            input_data: HookInput, tool_use_id: str | None, context: HookContext
        ) -> HookJSONOutput:
            return {
                "hookSpecificOutput": {
                    "hookEventName": "SubagentStart",
                    "additionalContext": "Subagent approved",
                }
            }

        transport = MockTransport()
        query = Query(
            transport=transport, is_streaming_mode=True, can_use_tool=None, hooks={}
        )

        callback_id = "test_subagent_start_hook"
        query.hook_callbacks[callback_id] = subagent_start_hook

        request = {
            "type": "control_request",
            "request_id": "test-subagent-start",
            "request": {
                "subtype": "hook_callback",
                "callback_id": callback_id,
                "input": {
                    "session_id": "sess-1",
                    "transcript_path": "/tmp/t",
                    "cwd": "/home",
                    "hook_event_name": "SubagentStart",
                    "agent_id": "agent-42",
                    "agent_type": "researcher",
                },
                "tool_use_id": None,
            },
        }

        await query._handle_control_request(request)

        response_data = json.loads(transport.written_messages[-1])
        result = response_data["response"]["response"]
        assert result["hookSpecificOutput"]["hookEventName"] == "SubagentStart"
        assert result["hookSpecificOutput"]["additionalContext"] == "Subagent approved"

    @pytest.mark.anyio
    async def test_post_tool_use_hook_with_updated_mcp_output(self):
        """Test PostToolUse hook returning updatedMCPToolOutput."""

        async def post_tool_hook(
            input_data: HookInput, tool_use_id: str | None, context: HookContext
        ) -> HookJSONOutput:
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PostToolUse",
                    "updatedMCPToolOutput": {"result": "modified output"},
                }
            }

        transport = MockTransport()
        query = Query(
            transport=transport, is_streaming_mode=True, can_use_tool=None, hooks={}
        )

        callback_id = "test_post_tool_mcp_hook"
        query.hook_callbacks[callback_id] = post_tool_hook

        request = {
            "type": "control_request",
            "request_id": "test-post-tool-mcp",
            "request": {
                "subtype": "hook_callback",
                "callback_id": callback_id,
                "input": {
                    "session_id": "sess-1",
                    "transcript_path": "/tmp/t",
                    "cwd": "/home",
                    "hook_event_name": "PostToolUse",
                    "tool_name": "mcp_tool",
                    "tool_input": {},
                    "tool_response": "original output",
                    "tool_use_id": "tu-123",
                },
                "tool_use_id": "tu-123",
            },
        }

        await query._handle_control_request(request)

        response_data = json.loads(transport.written_messages[-1])
        result = response_data["response"]["response"]
        assert result["hookSpecificOutput"]["updatedMCPToolOutput"] == {
            "result": "modified output"
        }

    @pytest.mark.anyio
    async def test_pre_tool_use_hook_with_additional_context(self):
        """Test PreToolUse hook returning additionalContext."""

        async def pre_tool_hook(
            input_data: HookInput, tool_use_id: str | None, context: HookContext
        ) -> HookJSONOutput:
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "allow",
                    "additionalContext": "Extra context for Claude",
                }
            }

        transport = MockTransport()
        query = Query(
            transport=transport, is_streaming_mode=True, can_use_tool=None, hooks={}
        )

        callback_id = "test_pre_tool_context_hook"
        query.hook_callbacks[callback_id] = pre_tool_hook

        request = {
            "type": "control_request",
            "request_id": "test-pre-tool-ctx",
            "request": {
                "subtype": "hook_callback",
                "callback_id": callback_id,
                "input": {
                    "session_id": "sess-1",
                    "transcript_path": "/tmp/t",
                    "cwd": "/home",
                    "hook_event_name": "PreToolUse",
                    "tool_name": "Bash",
                    "tool_input": {"command": "ls"},
                    "tool_use_id": "tu-456",
                },
                "tool_use_id": "tu-456",
            },
        }

        await query._handle_control_request(request)

        response_data = json.loads(transport.written_messages[-1])
        result = response_data["response"]["response"]
        assert (
            result["hookSpecificOutput"]["additionalContext"]
            == "Extra context for Claude"
        )
        assert result["hookSpecificOutput"]["permissionDecision"] == "allow"


class TestHookInitializeRegistration:
    """Test that new hook events can be registered through the initialize flow."""

    @pytest.mark.anyio
    async def test_new_hook_events_registered_in_hooks_config(self):
        """Test that all new hook event types can be configured in hooks dict."""

        async def noop_hook(
            input_data: HookInput, tool_use_id: str | None, context: HookContext
        ) -> HookJSONOutput:
            return {}

        # Verify all new hook events can be used as keys in the hooks config
        options = ClaudeAgentOptions(
            hooks={
                "Notification": [HookMatcher(hooks=[noop_hook])],
                "SubagentStart": [HookMatcher(hooks=[noop_hook])],
                "PermissionRequest": [HookMatcher(hooks=[noop_hook])],
            }
        )

        assert "Notification" in options.hooks
        assert "SubagentStart" in options.hooks
        assert "PermissionRequest" in options.hooks
        assert len(options.hooks) == 3
