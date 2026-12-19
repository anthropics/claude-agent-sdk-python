"""A loopback-only stand-in for the Messages API, for tests that run the real CLI.

It answers from a script, records what it was sent, and never forwards
anything. Requests must carry the synthetic key the test made up; no header is
recorded, so no credential can end up in a test log.
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


def text(value: str) -> dict[str, Any]:
    return {"type": "text", "text": value}


def tool_use(name: str, call_id: str, **arguments: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}


def thinking(value: str, signature: str) -> dict[str, Any]:
    return {"type": "thinking", "thinking": value, "signature": signature}


class Reply:
    """One scripted answer: content blocks, or an HTTP error when ``status`` is set."""

    def __init__(
        self,
        *blocks: dict[str, Any],
        stop_reason: str | None = None,
        status: int = 200,
        usage: dict[str, int] | None = None,
        hold: threading.Event | None = None,
        message: str = "scripted failure",
    ) -> None:
        self.blocks = list(blocks)
        calls = any(b["type"] == "tool_use" for b in blocks)
        self.stop_reason = stop_reason or ("tool_use" if calls else "end_turn")
        self.status = status
        self.message = message
        self.usage = usage
        # When set, the stream stops after its first content delta until released.
        self.hold = hold


class Gateway:
    def __init__(self, script: list[Reply], *, usage: dict[str, int] | None = None):
        self.script = list(script)
        self.key = "sk-ant-test-" + secrets.token_hex(24)
        self.requests: list[dict[str, Any]] = []
        self.other: list[tuple[str, str]] = []
        self.streaming = threading.Event()
        self.usage = usage or {
            "input_tokens": 25,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        }
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def reply_json(self, status: int, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                gateway.other.append(("GET", urlsplit(self.path).path))
                self.reply_json(404, {})

            def do_POST(self) -> None:
                path = urlsplit(self.path).path
                size = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(size) or b"{}")
                sent = self.headers.get("x-api-key", "")
                if not secrets.compare_digest(sent, gateway.key):
                    gateway.other.append(("POST unauthenticated", path))
                    error = {"type": "authentication_error", "message": "test key"}
                    self.reply_json(401, {"type": "error", "error": error})
                    return
                if path != "/v1/messages":
                    gateway.other.append(("POST", path))
                    self.reply_json(404, {})
                    return
                index = len(gateway.requests)
                gateway.requests.append(body)
                reply = gateway.script[index] if index < len(gateway.script) else None
                if reply is None or not body.get("stream") or reply.status != 200:
                    status = (
                        400 if reply is None or reply.status == 200 else reply.status
                    )
                    kind = (
                        "overloaded_error" if status == 529 else "invalid_request_error"
                    )
                    said = reply.message if reply is not None else "script exhausted"
                    error = {"type": kind, "message": said}
                    self.reply_json(status, {"type": "error", "error": error})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    for name, payload in gateway.events(
                        index, body.get("model"), reply
                    ):
                        line = f"event: {name}\ndata: {json.dumps(payload)}\n\n"
                        self.wfile.write(line.encode())
                        self.wfile.flush()
                        if reply.hold is not None and name == "content_block_delta":
                            gateway.streaming.set()
                            reply.hold.wait(30)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.worker = threading.Thread(
            target=self.server.serve_forever, args=(0.05,), daemon=True
        )
        self.worker.start()

    def events(
        self, index: int, model: str | None, reply: Reply
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        usage = reply.usage or self.usage
        yield (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": f"msg_mock_{index}",
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {**usage, "output_tokens": 1},
                },
            },
        )
        for i, block in enumerate(reply.blocks):
            start: dict[str, Any]
            deltas: list[dict[str, Any]]
            if block["type"] == "text":
                start = {"type": "text", "text": ""}
                deltas = [{"type": "text_delta", "text": block["text"]}]
            elif block["type"] == "thinking":
                start = {"type": "thinking", "thinking": "", "signature": ""}
                deltas = [
                    {"type": "thinking_delta", "thinking": block["thinking"]},
                    {"type": "signature_delta", "signature": block["signature"]},
                ]
            else:
                start = {**block, "input": {}}
                raw = json.dumps(block["input"])
                # Two pieces, so a reader has to join partial JSON.
                deltas = [
                    {"type": "input_json_delta", "partial_json": raw[: len(raw) // 2]},
                    {"type": "input_json_delta", "partial_json": raw[len(raw) // 2 :]},
                ]
            yield (
                "content_block_start",
                {"type": "content_block_start", "index": i, "content_block": start},
            )
            for delta in deltas:
                yield (
                    "content_block_delta",
                    {"type": "content_block_delta", "index": i, "delta": delta},
                )
            yield "content_block_stop", {"type": "content_block_stop", "index": i}
        yield (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": reply.stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": 7},
            },
        )
        yield "message_stop", {"type": "message_stop"}

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.worker.join()


def isolated_env(root: Path, gateway: Gateway) -> dict[str, str]:
    """The whole environment for a CLI that may reach nothing but ``gateway``.

    ``HOME`` and ``CLAUDE_CONFIG_DIR`` are temporary, so no real session,
    setting or credential is read or written.
    """
    keep = {k: os.environ[k] for k in ("TMPDIR", "LANG") if k in os.environ}
    return {
        **keep,
        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.defpath,
        "HOME": str(root),
        "CLAUDE_CONFIG_DIR": str(root / "config"),
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_TELEMETRY": "1",
        "DISABLE_AUTOUPDATER": "1",
        "ANTHROPIC_BASE_URL": gateway.url,
        "ANTHROPIC_API_KEY": gateway.key,
    }
