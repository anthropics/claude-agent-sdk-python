"""query() against a stand-in CLI whose stderr is not valid UTF-8 (#1650).

The stand-in writes one invalid UTF-8 byte sequence to stderr, then far more
than an OS pipe buffer holds (about 64 KiB), and only then answers on stdout.
With a strict decoder the stderr reader stopped at the bad bytes, nothing
drained the pipe, and the stand-in blocked on a stderr write before it could
answer, so the turn hung.

Every test here runs under both asyncio and trio (``anyio_backend`` in
conftest.py).
"""

import sys
import textwrap
from pathlib import Path

import anyio
import pytest

from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(sys.platform == "win32", reason="spawns a shebang script"),
]

STDERR_LINES = 8000  # about 400 KB, well past any OS pipe buffer

FAKE_CLI = textwrap.dedent(
    f"""
    #!/usr/bin/env python3
    import json, os, sys

    if "-v" in sys.argv or "--version" in sys.argv:
        print("2.1.999 (Claude Code)")
        sys.exit(0)

    def emit(obj):
        print(json.dumps(obj), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "control_request":
            emit({{"type": "control_response",
                  "response": {{"subtype": "success",
                               "request_id": msg["request_id"],
                               "response": {{}}}}}})
        elif kind == "user":
            os.write(2, b"warning: bad bytes \\xff\\xfe here\\n")
            for i in range({STDERR_LINES}):
                os.write(2, ("line %d %s\\n" % (i, "x" * 40)).encode())
            emit({{"type": "result", "subtype": "success", "duration_ms": 1,
                  "duration_api_ms": 1, "is_error": False, "num_turns": 1,
                  "session_id": "s", "result": "DONE"}})
            break
    """
).lstrip()


async def test_invalid_utf8_on_stderr_does_not_stop_the_reader(
    tmp_path: Path,
) -> None:
    script = tmp_path / "fake_claude.py"
    script.write_text(FAKE_CLI)
    script.chmod(0o755)

    lines: list[str] = []
    options = ClaudeAgentOptions(cli_path=str(script), stderr=lines.append)

    with anyio.fail_after(20):
        messages = [m async for m in query(prompt="go", options=options)]

    assert [m.result for m in messages if isinstance(m, ResultMessage)] == ["DONE"]
    # The bad bytes are replaced, not dropped with the rest of the stream.
    assert lines[0] == "warning: bad bytes \ufffd\ufffd here"
    assert lines[-1].startswith(f"line {STDERR_LINES - 1} ")
    assert len(lines) == STDERR_LINES + 1
