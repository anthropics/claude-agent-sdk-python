"""Regression coverage for the cross-platform .env hook example."""

import asyncio
import importlib.util
from pathlib import Path


def _load_hooks_example():
    path = Path(__file__).resolve().parents[1] / "examples" / "hooks.py"
    spec = importlib.util.spec_from_file_location("sdk_hooks_example", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_env_guard_matches_windows_and_posix_paths():
    hooks = _load_hooks_example()
    for path in (
        ".env",
        "/home/user/project/.env",
        r"C:\\Users\\me\\project\\.env",
        r"C:/Users/me\\project/.env",
    ):
        assert hooks.is_env_file_path(path), path

    for path in ("/tmp/.env.example", r"C:\\work\\.env.local", "/tmp/env", "/tmp/.env/other"):
        assert not hooks.is_env_file_path(path), path


def test_env_guard_denies_write_and_edit_on_windows():
    hooks = _load_hooks_example()
    for tool in ("Write", "Edit", "MultiEdit"):
        result = asyncio.run(
            hooks.protect_env_file(
                {"tool_name": tool, "tool_input": {"file_path": r"C:\\work\\.env"}},
                None,
                {},
            )
        )
        assert result["hookSpecificOutput"]["permissionDecision"] == "deny"

    result = asyncio.run(
        hooks.protect_env_file(
            {"tool_name": "Read", "tool_input": {"file_path": r"C:\\work\\.env"}},
            None,
            {},
        )
    )
    assert result == {}
