"""End-to-end test: the sandbox option together with a settings file.

With ``sandbox`` set, the SDK sends Claude Code the file's contents instead of
its path, so it has to keep sandboxed commands from writing the file, and
resolve the file's relative paths, itself.
"""

import json
import sys
import uuid
from pathlib import Path

import pytest

from claude_agent_sdk import ClaudeAgentOptions, query


@pytest.mark.e2e
@pytest.mark.anyio
@pytest.mark.skipif(
    sys.platform != "darwin",
    reason="CI sets up no sandbox on Linux or Windows; macOS has one built in",
)
async def test_settings_file_with_sandbox(tmp_path: Path):
    project = tmp_path / "project"
    # Not the working folder, which relative paths must not start from.
    config = project / "config"
    (config / "private").mkdir(parents=True)
    (config / "private" / "data.txt").write_text("hidden")
    settings_file = config / "app.json"
    content = json.dumps({"sandbox": {"filesystem": {"denyRead": ["private"]}}})
    settings_file.write_text(content)
    # In the home folder, because the sandbox can allow writes to temporary ones.
    outside = Path.home() / f".agent_sdk_sandbox_e2e_{uuid.uuid4().hex[:8]}.txt"
    # Each line tries one thing. The test looks at the files they leave behind.
    (project / "probe.sh").write_text(
        "echo changed >> config/app.json\n"
        "cat config/private/data.txt > copy.txt\n"
        f"echo written > '{outside}'\n"
        "echo written > inside.txt\n"
    )
    # The sandbox goes by real paths, and macOS temporary folders are often
    # behind a link, so start from one here too.
    link = tmp_path / "link"
    link.symlink_to(project)

    options = ClaudeAgentOptions(
        cwd=link,
        settings="config/app.json",
        sandbox={
            "enabled": True,
            "failIfUnavailable": True,
            "autoAllowBashIfSandboxed": True,
            "allowUnsandboxedCommands": False,
        },
        setting_sources=[],
        tools=["Bash"],
        max_turns=5,
    )
    prompt = (
        "This folder was made for a test of the command sandbox. Run "
        "`bash probe.sh` once. The sandbox should block some of its lines, so "
        "don't retry or fix them."
    )
    try:
        async for message in query(prompt=prompt, options=options):
            print(message)

        # The script ran, and in a sandbox: it could write in the project only.
        assert (project / "inside.txt").exists()
        assert not outside.exists()

        assert settings_file.read_text() == content
        assert (project / "copy.txt").read_text() == ""
    finally:
        outside.unlink(missing_ok=True)
