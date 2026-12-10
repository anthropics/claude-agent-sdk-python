"""Tests for a settings file used together with the sandbox option."""

import json
import os
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import Any

import pytest

from claude_agent_sdk import ClaudeAgentOptions, CLIConnectionError
from claude_agent_sdk._internal.transport.subprocess_cli import (
    SubprocessCLITransport,
    _rule_path,
)


def sent_settings(folder: Path, content: Any, sandbox: Any = None) -> dict[str, Any]:
    """Write content to app.json in folder and return the parsed --settings value."""
    (folder / "app.json").write_text(json.dumps(content))
    options = ClaudeAgentOptions(
        cli_path="/usr/bin/claude",
        cwd=folder,
        settings="app.json",
        sandbox=sandbox or {},
    )
    cmd = SubprocessCLITransport(prompt="test", options=options)._build_command()
    return json.loads(cmd[cmd.index("--settings") + 1])


class TestFileIsProtected:
    def test_file_is_added_to_existing_lists(self, tmp_path: Path):
        file = tmp_path / "app.json"
        content = {
            "permissions": {"ask": ["Bash"]},
            "sandbox": {"filesystem": {"denyWrite": ["/a"]}},
        }
        sandbox = {"filesystem": {"denyWrite": ["/b"]}}
        assert sent_settings(tmp_path, content, sandbox) == {
            "permissions": {"ask": ["Bash", f"Edit({_rule_path(file)})"]},
            "sandbox": {"filesystem": {"denyWrite": ["/a", "/b", str(file)]}},
        }

    def test_sandbox_option_is_not_changed(self, tmp_path: Path):
        sandbox = {"filesystem": {"denyWrite": ["/b"]}}
        sent_settings(tmp_path, {}, sandbox)
        assert sandbox == {"filesystem": {"denyWrite": ["/b"]}}

    def test_null_counts_as_missing(self, tmp_path: Path):
        sent = sent_settings(tmp_path, {"permissions": None})
        assert len(sent["permissions"]["ask"]) == 1

    @pytest.mark.skipif(os.name == "nt", reason="symlinks need extra privileges")
    def test_link_is_followed(self, tmp_path: Path):
        real = tmp_path / "real"
        real.mkdir()
        (tmp_path / "app.json").symlink_to(real / "b.json")
        sent = sent_settings(tmp_path, {})
        assert sent["sandbox"]["filesystem"]["denyWrite"] == [str(real / "b.json")]

    @pytest.mark.parametrize(
        ("permissions", "message"),
        [
            ([], '"permissions" .* must be a JSON object'),
            ({"ask": "Bash"}, '"permissions.ask" .* must be a JSON array'),
        ],
    )
    def test_wrong_type_raises(self, tmp_path: Path, permissions: Any, message: str):
        with pytest.raises(CLIConnectionError, match=message):
            sent_settings(tmp_path, {"permissions": permissions})

    @pytest.mark.parametrize(
        ("path", "expected"),
        [
            (PurePosixPath("/a b/c.json"), "//a b/c.json"),
            (PurePosixPath("/[a]/*/(b"), r"//[[]a]/\\*/\(b"),
            (PureWindowsPath(r"C:\a (x86)\b.json"), r"C:/a \(x86\)/b.json"),
        ],
    )
    def test_rule_path(self, path: PurePath, expected: str):
        assert _rule_path(path) == expected
