"""A plan-only repository advisor for an in-process SDK MCP server."""

import json
import math
import os
import signal
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from typing import Any

import anyio

from . import SdkMcpTool

_RELEASE = "aqua:Mattbusel/throng@0.5.20"


async def _run(command: list[str], *, data: bytes = b"") -> bytes:
    # A check started by Throng may outlive its parent and hold stdout open.
    async with await anyio.open_process(
        command, stderr=subprocess.DEVNULL, start_new_session=sys.platform != "win32"
    ) as process:
        try:
            assert process.stdin and process.stdout
            async with process.stdin:
                if data:
                    await process.stdin.send(data)
            output = bytearray()
            async for chunk in process.stdout:
                output.extend(chunk)
            code = await process.wait()
        except BaseException:
            with suppress(ProcessLookupError):
                if sys.platform != "win32":
                    os.killpg(process.pid, signal.SIGKILL)
                elif process.returncode is None:
                    process.kill()
            raise
    if code:
        raise subprocess.CalledProcessError(code, command)
    return bytes(output)


def create_throng_plan_tool(
    *, repo: Path, install: bool = False, timeout: float = 180
) -> SdkMcpTool[dict[str, Any]]:
    """Let the agent request a second opinion without exposing all Throng tools.

    Register this tool only for trusted checkouts in an isolated environment.
    Throng can inspect code, run checks, retain local sessions and send context
    to its configured provider, which may incur charges. Plan mode is not a
    security sandbox. Keep the SDK's normal tool permission checks enabled.

    By default, install the Throng CLI on PATH first. With install=True, mise
    downloads the pinned GitHub release when the tool is invoked. Neither the
    checkout nor the installation policy can be selected by the model.

    Example:
        planner = create_throng_plan_tool(repo=Path("/workspace"))
        server = create_sdk_mcp_server(name="review", tools=[planner])
        options = ClaudeAgentOptions(mcp_servers={"review": server})
    """
    root = repo.resolve(strict=True)
    if not root.is_dir() or timeout <= 0 or not math.isfinite(timeout):
        raise ValueError("Expected a repository directory and positive finite timeout")

    def result(text: str, *, error: bool = False) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": text}], "isError": error}

    async def plan(args: dict[str, Any]) -> dict[str, Any]:
        task = args.get("task")
        if not isinstance(task, str) or not task.strip() or set(args) != {"task"}:
            return result("Provide a non-empty task.", error=True)

        # Avoid repository overrides of provider settings or MCP discovery.
        for path in (".throng/config.toml", ".throng/mcp.json", ".mcp.json"):
            if (root / path).exists() or (root / path).is_symlink():
                return result(
                    "Use a checkout without local Throng or MCP settings.", error=True
                )

        try:
            with anyio.fail_after(timeout):
                binary = "throng"
                if install:
                    # Resolve the executable so cancellation targets Throng directly.
                    await _run(["mise", "--no-config", "install", _RELEASE])
                    resolved = await _run(
                        ["mise", "--no-config", "which", "--tool", _RELEASE, "throng"]
                    )
                    binary = resolved.decode().strip()
                    if not Path(binary).is_absolute():
                        return result("Could not locate Throng.", error=True)
                proc = await _run(
                    [
                        binary,
                        "--repo",
                        str(root),
                        "--mode",
                        "plan",
                        "--json",
                        "-p",
                        "-",
                    ],
                    data=task.encode(),
                )
        except TimeoutError:
            return result("Throng timed out.", error=True)
        except (
            OSError,
            subprocess.CalledProcessError,
            UnicodeError,
            anyio.BrokenResourceError,
        ):
            return result(
                "Could not run Throng. Check installation and model settings.",
                error=True,
            )

        # Earlier JSONL events may echo the task, tool output or repository data.
        try:
            final = json.loads(proc.rstrip().split(b"\n")[-1])
        except (ValueError, UnicodeError):
            final = None
        if (
            isinstance(final, dict)
            and final.get("type") == "result"
            and final.get("exit_code") == 0
        ):
            outcome = final.get("outcome")
            if isinstance(outcome, dict) and not outcome.get("stopped"):
                text = outcome.get("text")
                if isinstance(text, str) and text.strip():
                    return result(text)
        return result("Throng did not finish a plan.", error=True)

    return SdkMcpTool(
        name="throng_plan",
        description="Request a plan from Throng for the configured repository.",
        input_schema={
            "type": "object",
            "properties": {"task": {"type": "string", "minLength": 1}},
            "required": ["task"],
            "additionalProperties": False,
        },
        handler=plan,
    )
