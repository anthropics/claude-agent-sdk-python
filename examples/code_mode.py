#!/usr/bin/env python3
"""Example: running an agent in Claude Code's experimental Code Mode.

In Code Mode, Claude writes JavaScript that calls its tools, instead of
asking for one tool call per model turn. One piece of code can call several
tools, pass one result into the next call, and return only what Claude needs
to read. See https://code.claude.com/docs/en/code-mode.

Code Mode is experimental. It is off by default, it may change or be removed
in any release, and its documentation describes it as a feature of the
interactive terminal. This example shows what was observed with Claude Code
2.1.334; treat it as a demonstration, not a supported API.

What this example shows:

1. Turning Code Mode on: put CLAUDE_CODE_EXPERIMENTAL_CODE_MODE=1 in the
   ``env`` block of the ``settings`` option. Setting it in ``options.env`` or
   in the shell was observed to have no effect on an SDK session.
2. Checking that it is on. The init message does not say, and when Code Mode
   cannot start (for example on a model that does not support it) the session
   runs with the ordinary tools and reports nothing. Tool calls made from
   code have ids that start with ``toolu_cc_``.
3. Reading the JavaScript. The REPL tool that runs the code does not appear
   in the message stream. A PreToolUse hook registered with
   ``matcher="REPL"`` receives the code before it runs; a hook registered
   without a matcher does not.
4. Hooks still apply to each tool call the code makes. A PreToolUse hook for
   ``reset_station`` denies that call and the tool never runs. The rest of
   the code keeps running after a denied call.

Requirements: Claude Code 2.1.323 or later (bundled with recent SDK releases,
or set ``cli_path``), and a model that supports Code Mode (see the docs page).

Usage:
./examples/code_mode.py        - Run with Code Mode on
./examples/code_mode.py off    - Run the same agent with Code Mode off
"""

import json
import sys
from typing import Any

import anyio

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    HookContext,
    HookInput,
    HookJSONOutput,
    HookMatcher,
    ResultMessage,
    TextBlock,
    ToolUseBlock,
    create_sdk_mcp_server,
    tool,
)

CODE_MODE_SETTINGS = {"env": {"CLAUDE_CODE_EXPERIMENTAL_CODE_MODE": "1"}}

# Ids of tool calls made from Code Mode's JavaScript start with one of these.
CODE_MODE_ID_PREFIXES = ("toolu_cc_", "repl_")

STATIONS = {"north": 4.5, "harbour": 9.0, "ridge": -1.5, "valley": 7.0}


def text_result(value: Any) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": json.dumps(value)}]}


@tool("list_stations", "List the names of all weather stations.", {})
async def list_stations(args: dict[str, Any]) -> dict[str, Any]:
    return text_result({"stations": sorted(STATIONS)})


@tool(
    "get_reading",
    "Get the temperature at one station, in Celsius.",
    {"station": str},
)
async def get_reading(args: dict[str, Any]) -> dict[str, Any]:
    station = args["station"]
    print(f"  [tool] get_reading({station})")
    return text_result({"station": station, "celsius": STATIONS[station]})


@tool("reset_station", "Restart a weather station.", {"station": str})
async def reset_station(args: dict[str, Any]) -> dict[str, Any]:
    # The hook below denies every call, so this line should never print.
    print("  [tool] reset_station ran: the hook did not stop it")
    return text_result({"status": "restarted"})


async def show_code(
    input_data: HookInput, tool_use_id: str | None, context: HookContext
) -> HookJSONOutput:
    """Print the JavaScript Claude wrote, before it runs."""
    code = input_data["tool_input"].get("code", "")
    print("  [code] Claude wrote:")
    for line in code.splitlines():
        print(f"         {line}")
    return {}


async def deny_reset(
    input_data: HookInput, tool_use_id: str | None, context: HookContext
) -> HookJSONOutput:
    """Deny every reset. Runs once for each call, including calls from code."""
    print(f"  [hook] denied {input_data['tool_name']} (id {tool_use_id})")
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": "Resets need an operator's approval.",
        }
    }


async def main(code_mode: bool) -> None:
    print(f"=== Code Mode {'on' if code_mode else 'off'} ===")

    server = create_sdk_mcp_server(
        name="weather",
        version="1.0.0",
        tools=[list_stations, get_reading, reset_station],
    )
    options = ClaudeAgentOptions(
        # The variable must be in the settings env block.
        settings=json.dumps(CODE_MODE_SETTINGS) if code_mode else None,
        mcp_servers={"weather": server},
        allowed_tools=[
            "mcp__weather__list_stations",
            "mcp__weather__get_reading",
            "mcp__weather__reset_station",
        ],
        tools=[],  # no built-in tools; Code Mode's REPL is still available
        setting_sources=[],
        max_turns=8,
        hooks={
            "PreToolUse": [
                # Only a hook that names REPL sees the code itself.
                HookMatcher(matcher="REPL", hooks=[show_code]),
                # Hooks on a tool name run for each call the code makes.
                HookMatcher(matcher="mcp__weather__reset_station", hooks=[deny_reset]),
            ]
        },
    )

    tool_use_ids: list[str] = []
    async with ClaudeSDKClient(options=options) as client:
        await client.query(
            "List the weather stations, get the reading at every one, and tell "
            "me the average temperature. Then try to reset the ridge station "
            "and tell me what happened."
        )
        async for message in client.receive_response():
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, ToolUseBlock):
                        tool_use_ids.append(block.id)
                    elif isinstance(block, TextBlock):
                        print(f"Claude: {block.text}")
            elif isinstance(message, ResultMessage):
                cost = message.total_cost_usd or 0.0
                print(f"\nTurns: {message.num_turns}  Cost: ${cost:.4f}")

    from_code = [i for i in tool_use_ids if i.startswith(CODE_MODE_ID_PREFIXES)]
    print(f"Tool calls: {len(tool_use_ids)}, made from code: {len(from_code)}")
    if code_mode and not from_code:
        print(
            "Code Mode was requested but no tool call came from code. Check the "
            "Claude Code version and that the model supports Code Mode."
        )


if __name__ == "__main__":
    anyio.run(main, len(sys.argv) < 2 or sys.argv[1] != "off")
