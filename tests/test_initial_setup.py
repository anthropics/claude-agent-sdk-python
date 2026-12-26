"""Check hook installation from regular checkouts and linked worktrees."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


@pytest.mark.skipif(
    os.name == "nt" or not shutil.which("bash") or not shutil.which("git"),
    reason="requires POSIX Bash and Git",
)
@pytest.mark.parametrize("linked_worktree", [False, True])
def test_initial_setup_installs_shared_pre_push_hook(
    tmp_path: Path, linked_worktree: bool
) -> None:
    repo = tmp_path / "main checkout"
    subprocess.run(["git", "init", "--template=", str(repo)], check=True)
    (repo / ".git" / "hooks").mkdir()
    checkout = repo
    if linked_worktree:
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "--allow-empty",
                "-m",
                "Initial commit",
            ],
            cwd=repo,
            check=True,
        )
        checkout = tmp_path / "linked checkout"
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(checkout)],
            cwd=repo,
            check=True,
        )

    scripts = checkout / "scripts"
    scripts.mkdir()
    for name in ("initial-setup.sh", "pre-push"):
        shutil.copyfile(SCRIPTS_DIR / name, scripts / name)

    subprocess.run(
        ["bash", str(scripts / "initial-setup.sh")], cwd=tmp_path, check=True
    )

    hook = repo / ".git" / "hooks" / "pre-push"
    assert hook.read_bytes() == (SCRIPTS_DIR / "pre-push").read_bytes()
    assert hook.stat().st_mode & 0o111
