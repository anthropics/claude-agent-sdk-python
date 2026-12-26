"""Handles tool permission requests for ``can_use_tool``.

A change to this file takes two people: see ``.claude/approvals.yml``.
"""

import logging
from dataclasses import replace
from typing import Any

from ..types import (
    CanUseTool,
    ClaudeAgentOptions,
    PermissionResultAllow,
    PermissionResultDeny,
    PermissionUpdate,
    SDKControlPermissionRequest,
    ToolPermissionContext,
    _warn_if_can_use_tool_shadowed,
)

logger = logging.getLogger(__name__)


def configure_can_use_tool(options: ClaudeAgentOptions) -> ClaudeAgentOptions:
    """Validate ``can_use_tool`` and route permission prompts over stdio.

    Shared by ``query()`` and ``ClaudeSDKClient.connect()`` so both entry
    points enforce the same rules. Returns ``options`` unchanged when no
    callback is set; otherwise checks it is not combined with
    ``permission_prompt_tool_name``, emits the shadowing advisory, and returns
    a copy with ``permission_prompt_tool_name="stdio"`` so the CLI sends
    permission requests over the control protocol.

    Raises:
        ValueError: If both ``can_use_tool`` and ``permission_prompt_tool_name``
            are set.
    """
    if not options.can_use_tool:
        return options
    # canUseTool and permission_prompt_tool_name are mutually exclusive
    if options.permission_prompt_tool_name:
        raise ValueError(
            "can_use_tool callback cannot be used with permission_prompt_tool_name. "
            "Please use one or the other."
        )
    _warn_if_can_use_tool_shadowed(options)
    return replace(options, permission_prompt_tool_name="stdio")


async def answer_permission_request(
    can_use_tool: CanUseTool | None, request: SDKControlPermissionRequest
) -> dict[str, Any]:
    """Ask ``can_use_tool`` about a tool call and return the reply for the CLI."""
    original_input = request["input"]
    if not can_use_tool:
        raise Exception("canUseTool callback is not provided")

    context = ToolPermissionContext(
        signal=None,  # TODO: Add abort signal support
        suggestions=[
            PermissionUpdate.from_dict(s)
            for s in (request.get("permission_suggestions") or [])
        ],
        tool_use_id=request.get("tool_use_id"),
        agent_id=request.get("agent_id"),
        blocked_path=request.get("blocked_path"),
        decision_reason=request.get("decision_reason"),
        title=request.get("title"),
        display_name=request.get("display_name"),
        description=request.get("description"),
        auto_mode_unchecked=(request.get("auto_mode_unchecked") is True),
        mcp_server=request.get("mcp_server"),
        default_to_no=request.get("default_to_no"),
        suppress_always_allow_rule=request.get("suppress_always_allow_rule"),
        matched_ask_rule=request.get("matched_ask_rule"),
        decision_reason_type=request.get("decision_reason_type"),
        classifier_approvable=request.get("classifier_approvable"),
        requires_user_interaction=request.get("requires_user_interaction"),
    )

    tool_name = request["tool_name"]
    response = await can_use_tool(
        tool_name,
        request["input"],
        context,
    )

    # Convert PermissionResult to expected dict format
    if isinstance(response, PermissionResultAllow):
        result: dict[str, Any] = {
            "behavior": "allow",
            "updatedInput": (
                response.updated_input
                if response.updated_input is not None
                else original_input
            ),
        }
        if response.updated_permissions is not None:
            updates = _permission_updates_to_wire(response.updated_permissions)
            if updates is not None:
                result["updatedPermissions"] = updates
    elif isinstance(response, PermissionResultDeny):
        # Claude Code can put this message in an error tool result, and the
        # API refuses one with empty content.
        deny_message = response.message
        if not deny_message or deny_message.isspace():
            deny_message = f"Permission to use {tool_name} has been denied."
        result = {"behavior": "deny", "message": deny_message}
        if response.interrupt:
            result["interrupt"] = response.interrupt
    else:
        raise TypeError(
            f"Tool permission callback must return PermissionResult (PermissionResultAllow or PermissionResultDeny), got {type(response)}"
        )

    return result


def _permission_updates_to_wire(
    updates: list[PermissionUpdate],
) -> list[dict[str, Any]] | None:
    """Convert the permission updates of a ``can_use_tool`` allow result.

    Returns ``None``, and logs a warning, if any update cannot be converted.
    The updates are sent all together or not at all, because the one that
    failed may be a restriction the others were meant to come with.
    """
    wire: list[dict[str, Any]] = []
    for index, update in enumerate(updates):
        try:
            wire.append(update.to_dict())
        except ValueError as e:
            logger.warning(
                "The can_use_tool callback allowed the tool call, but none of its "
                "permission updates were applied, because updated_permissions[%d] "
                "cannot be sent: %s",
                index,
                e,
            )
            return None
    return wire
