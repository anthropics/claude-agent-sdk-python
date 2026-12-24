"""Tests for a settings file used together with the sandbox option."""

import json
import os
import sys
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import Any

import pytest

from claude_agent_sdk import ClaudeAgentOptions
from claude_agent_sdk._internal.transport.subprocess_cli import (
    SubprocessCLITransport,
    _rule_path,
)


def sent_settings(
    folder: Path, content: Any, sandbox: Any = None, **kwargs: Any
) -> dict[str, Any]:
    """Write content to app.json in folder and return the parsed --settings value."""
    (folder / "app.json").write_text(json.dumps(content))
    options = ClaudeAgentOptions(
        cli_path="/usr/bin/claude",
        cwd=folder,
        settings="app.json",
        sandbox=sandbox or {},
        **kwargs,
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
        sent = sent_settings(tmp_path, {"sandbox": {"filesystem": {"denyRead": ["a"]}}})
        assert sent["sandbox"]["filesystem"]["denyRead"] == [str(real / "a")]
        assert sent["sandbox"]["filesystem"]["denyWrite"] == [str(real / "b.json")]

    @pytest.mark.parametrize(
        "content",
        [
            {"permissions": ["Bash"]},
            {"permissions": {"ask": "Bash"}},
            {"sandbox": {"filesystem": []}},
            {"sandbox": {"filesystem": {"denyWrite": "/a"}}},
        ],
    )
    def test_wrong_type_is_sent_unchanged(self, tmp_path: Path, content: Any):
        sent = sent_settings(tmp_path, content)
        assert {**sent, **content} == sent

    @pytest.mark.parametrize(
        ("default_mode", "kwargs", "asks"),
        [
            (None, {"permission_mode": "bypassPermissions"}, False),
            (None, {"extra_args": {"dangerously-skip-permissions": None}}, False),
            (None, {"extra_args": {"permission-mode": "bypassPermissions"}}, False),
            ("bypassPermissions", {}, False),
            ("bypassPermissions", {"permission_mode": "acceptEdits"}, True),
            (
                None,
                {
                    "permission_mode": "bypassPermissions",
                    "extra_args": {"permission-mode": "acceptEdits"},
                },
                True,
            ),
        ],
    )
    def test_no_ask_rule_in_bypass_mode(
        self, tmp_path: Path, default_mode: str | None, kwargs: Any, asks: bool
    ):
        permissions = {"defaultMode": default_mode} if default_mode else {}
        sent = sent_settings(tmp_path, {"permissions": permissions}, **kwargs)
        assert ("ask" in sent["permissions"]) is asks
        assert sent["sandbox"]["filesystem"]["denyWrite"] == [
            str(tmp_path / "app.json")
        ]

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


class TestRelativePaths:
    @pytest.mark.parametrize(
        ("key", "path"),
        [
            ("allowRead", "a"),
            ("allowWrite", ".."),
            ("denyRead", "./a/**"),
            ("denyWrite", "~a"),
        ],
    )
    def test_sandbox_path(self, tmp_path: Path, key: str, path: str):
        sent = sent_settings(tmp_path, {"sandbox": {"filesystem": {key: [path]}}})
        assert Path(sent["sandbox"]["filesystem"][key][0]) == tmp_path / path

    def test_credentials_file(self, tmp_path: Path):
        files = [{"path": "a", "mode": "deny"}]
        sent = sent_settings(tmp_path, {"sandbox": {"credentials": {"files": files}}})
        assert sent["sandbox"]["credentials"]["files"] == [
            {"path": str(tmp_path / "a"), "mode": "deny"}
        ]

    @pytest.mark.parametrize(
        ("key", "tool"), [("allow", "Edit"), ("ask", "Read"), ("deny", "Read")]
    )
    def test_rule(self, tmp_path: Path, key: str, tool: str):
        sent = sent_settings(tmp_path, {"permissions": {key: [f"{tool}(/a/**)"]}})
        assert sent["permissions"][key][0] == f"{tool}({_rule_path(tmp_path)}/a/**)"

    def test_relative_allows_are_dropped_when_option_denies_reads(self, tmp_path: Path):
        content = {
            "permissions": {"allow": ["Edit(/a)", "Bash"], "deny": ["Read(/b)"]},
            "sandbox": {"filesystem": {"allowRead": ["a"], "allowWrite": ["a", "/c"]}},
        }
        sent = sent_settings(tmp_path, content, {"filesystem": {"denyRead": ("/d",)}})
        assert sent["permissions"]["allow"] == ["Bash"]
        assert sent["permissions"]["deny"] == [f"Read({_rule_path(tmp_path)}/b)"]
        assert sent["sandbox"]["filesystem"]["allowRead"] == []
        assert sent["sandbox"]["filesystem"]["allowWrite"] == ["/c"]

    def test_other_entries_are_kept(self, tmp_path: Path):
        paths = ["/a", "//a", "~", " ~/a", str(tmp_path), 1]
        rules = ["Read(//a)", "Read(~/a)", "Read(./a)", "Read", "Bash(/bin/ls)", 1]
        content = {
            "permissions": {"deny": rules},
            "sandbox": {"filesystem": {"denyRead": paths}},
        }
        sent = sent_settings(tmp_path, content)
        assert sent["permissions"]["deny"] == rules
        assert sent["sandbox"]["filesystem"]["denyRead"] == paths

    def test_paths_expanded_on_windows_are_kept(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr("platform.system", lambda: "Windows")
        paths = [r"%USERPROFILE%\.ssh", r"%ProgramFiles(x86)%\Vendor\app", r"~\a"]
        sent = sent_settings(tmp_path, {"sandbox": {"filesystem": {"denyRead": paths}}})
        assert sent["sandbox"]["filesystem"]["denyRead"] == paths

    def test_percent_with_separator_is_not_treated_as_windows_env_var(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr("platform.system", lambda: "Windows")
        sent = sent_settings(
            tmp_path,
            {"sandbox": {"filesystem": {"denyRead": [r"%50\foo%20"]}}},
        )
        assert sent["sandbox"]["filesystem"]["denyRead"] == [
            f"{tmp_path}{os.sep}%50\\foo%20"
        ]

    @pytest.mark.skipif(
        sys.platform != "win32", reason="Windows drive-root Path semantics"
    )
    def test_settings_file_env_var_allow_read_filtered_by_sandbox_deny_read(
        self, tmp_path: Path
    ):
        sent = sent_settings(
            tmp_path,
            {
                "sandbox": {
                    "filesystem": {
                        "allowRead": [
                            r"%ProgramFiles(x86)%\Vendor\app",
                            r"%USERPROFILE%\.ssh\id_rsa",
                        ]
                    }
                }
            },
            sandbox={"filesystem": {"denyRead": [r"%userprofile%\.ssh"]}},
            env={
                "ProgramFiles(x86)": r"C:\Program Files (x86)",
                "USERPROFILE": r"C:\Users\alice",
            },
        )
        assert sent["sandbox"]["filesystem"]["allowRead"] == [
            r"%ProgramFiles(x86)%\Vendor\app"
        ]

    def test_paths_in_the_sandbox_option_are_kept(self, tmp_path: Path):
        sent = sent_settings(tmp_path, {}, {"filesystem": {"denyRead": ["a"]}})
        assert sent["sandbox"]["filesystem"]["denyRead"] == ["a"]
