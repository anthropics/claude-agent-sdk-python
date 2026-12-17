"""Tests for SubprocessCLITransport's public process accessors."""

from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport
from claude_agent_sdk.types import ClaudeAgentOptions


def _transport() -> SubprocessCLITransport:
    return SubprocessCLITransport(
        prompt="test", options=ClaudeAgentOptions(cli_path="/usr/bin/claude")
    )


def test_pid_is_none_before_connect():
    t = _transport()
    assert t.pid is None
    assert t.process is None


def test_pid_and_process_return_the_running_process():
    t = _transport()
    fake = type("FakeProcess", (), {"pid": 4242})()
    t._process = fake
    assert t.pid == 4242
    assert t.process is fake
