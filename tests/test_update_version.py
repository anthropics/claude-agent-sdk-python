"""Tests for scripts/update_version.py and how the release workflows use it."""

import importlib.util
import json
import re
import string
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).parent.parent
_SCRIPT = _REPO_ROOT / "scripts" / "update_version.py"

# scripts/ is not a package, so load update_version.py by path (same approach
# as tests/test_build_wheel.py).
_spec = importlib.util.spec_from_file_location("update_version", _SCRIPT)
assert _spec is not None and _spec.loader is not None
update_version_module = importlib.util.module_from_spec(_spec)
sys.modules["update_version"] = update_version_module
_spec.loader.exec_module(update_version_module)

validate_version = update_version_module.validate_version
update_version = update_version_module.update_version
VERSION_PATTERN = update_version_module.VERSION_PATTERN


# A sample of released versions across the project's history.
REAL_VERSIONS = [
    "0.0.16",
    "0.0.25",
    "0.1.0",
    "0.1.9",
    "0.1.81",
    "0.2.82",
    "0.2.100",
    "0.2.119",
    "0.2.182",
]

FUTURE_VALID_VERSIONS = [
    "1.0.0",
    "10.20.30",
    "0.3.0a1",
    "0.3.0b2",
    "0.3.0rc1",
    "0.3.0.post1",
    "0.3.0.dev1",
    "0.3.0rc1.post2.dev3",
]


class TestAcceptsRealVersions:
    """VERSION_PATTERN must accept every version this project could publish."""

    @pytest.mark.parametrize("version", REAL_VERSIONS)
    def test_released_versions_validate(self, version: str) -> None:
        assert validate_version(version) == version

    @pytest.mark.parametrize("version", FUTURE_VALID_VERSIONS)
    def test_pep440_suffixed_versions_validate(self, version: str) -> None:
        assert validate_version(version) == version

    def test_every_git_tag_validates(self) -> None:
        """The real tag list, read from git, not a hand-copied sample.

        Skipped where there are no tags, such as CI's shallow checkout or an sdist.
        The sample above still covers the shapes.
        """
        try:
            result = subprocess.run(
                ["git", "tag", "--list", "v*"],
                cwd=_REPO_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
        except (subprocess.CalledProcessError, FileNotFoundError):  # pragma: no cover
            pytest.skip("git tags unavailable")

        tags = [t.strip() for t in result.stdout.splitlines() if t.strip()]
        if not tags:  # pragma: no cover
            pytest.skip("no tags in this checkout")

        for tag in tags:
            version = tag[1:]  # strip the leading "v"
            assert validate_version(version) == version, f"rejected released {tag}"


class TestRejectsOtherValues:
    """Only digits, dots and the PEP 440 suffix letters get through."""

    @pytest.mark.parametrize(
        "char", sorted(set(string.punctuation + string.whitespace + "\x00\x1b"))
    )
    def test_any_other_character_is_rejected(self, char: str) -> None:
        with pytest.raises(ValueError):
            validate_version(f"0.2.119{char}1")

    @pytest.mark.parametrize(
        "version",
        [
            "",
            "   ",
            "latest",
            "stable",
            "0.2",
            "0.2.119.4.5",
            "0.2.x",
            "-0.2.119",
            "0.2.119\n0.0.0",
            "0.2.119/0.2.120",
            " 0.2.119",
            "0.2.119 ",
            "0.2.119\n",
            "0.2.0182",
            "0.02.1",
            "00.2.1",
            "0.3.0rc01",
            "0.3.0.post01",
            "0.3.0.dev01",
            "\u0660.\u0662.\u0661",
            "1\u0660.2.1",
            "\uff10.\uff12.\uff11",
        ],
    )
    def test_not_a_version(self, version: str) -> None:
        with pytest.raises(ValueError):
            validate_version(version)

    def test_leading_v_is_rejected_with_a_useful_message(self) -> None:
        with pytest.raises(ValueError, match=r"no leading 'v'"):
            validate_version("v0.2.119")

    def test_error_message_names_the_source(self) -> None:
        with pytest.raises(ValueError, match="CUSTOM_SOURCE"):
            validate_version("nope", source="CUSTOM_SOURCE")

    def test_pattern_is_fullmatched_not_prefix_matched(self) -> None:
        assert VERSION_PATTERN.match("0.2.119;") is not None
        assert VERSION_PATTERN.fullmatch("0.2.119;") is None


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A minimal checkout: the two files update_version() rewrites."""
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "claude-agent-sdk"\nversion = "0.2.119"\n'
        '\n[tool.other]\nversion = "9.9.9"\n'  # must not be touched (count=1)
    )
    version_dir = tmp_path / "src" / "claude_agent_sdk"
    version_dir.mkdir(parents=True)
    (version_dir / "_version.py").write_text('__version__ = "0.2.119"\n')
    monkeypatch.chdir(tmp_path)
    return tmp_path


class TestUpdateVersion:
    """What actually lands in the two files."""

    def test_writes_both_files(self, repo: Path) -> None:
        update_version("0.2.120")
        assert 'version = "0.2.120"' in (repo / "pyproject.toml").read_text()
        assert (
            repo / "src" / "claude_agent_sdk" / "_version.py"
        ).read_text() == '__version__ = "0.2.120"\n'

    def test_only_the_first_version_field_is_rewritten(self, repo: Path) -> None:
        update_version("0.2.120")
        assert 'version = "9.9.9"' in (repo / "pyproject.toml").read_text()

    def test_written_version_py_is_importable_and_correct(self, repo: Path) -> None:
        update_version("0.3.0rc1")
        namespace: dict[str, object] = {}
        exec(  # noqa: S102 - executing the file we just generated is the test
            (repo / "src" / "claude_agent_sdk" / "_version.py").read_text(),
            namespace,
        )
        assert namespace["__version__"] == "0.3.0rc1"

    def test_missing_second_assignment_leaves_the_first_file_alone(
        self, repo: Path
    ) -> None:
        version_py = repo / "src" / "claude_agent_sdk" / "_version.py"
        version_py.write_text("# no assignment here\n")
        before = (repo / "pyproject.toml").read_text()

        with pytest.raises(ValueError, match="Could not find"):
            update_version("0.2.120")

        assert (repo / "pyproject.toml").read_text() == before


class TestRejectionLeavesFilesUntouched:
    @pytest.mark.parametrize(
        "version", ['0.2.119"', "0.2.119;", "\\1", "latest", "v0.2.119"]
    )
    def test_no_file_is_modified(self, repo: Path, version: str) -> None:
        pyproject = repo / "pyproject.toml"
        version_py = repo / "src" / "claude_agent_sdk" / "_version.py"
        before = (pyproject.read_text(), version_py.read_text())

        with pytest.raises(ValueError):
            update_version(version)

        assert (pyproject.read_text(), version_py.read_text()) == before


class TestSubstitute:
    """_substitute() keeps the value as it is, even one VERSION_PATTERN would reject."""

    @pytest.mark.parametrize("value", [r"\1", r"\g<0>", "\\", r"\n", r"0.2.119\1"])
    def test_backslashes_are_written_as_they_are(
        self, tmp_path: Path, value: str
    ) -> None:
        target = tmp_path / "pyproject.toml"
        target.write_text('version = "0.0.0"\n')

        result = update_version_module._substitute(
            target, r'^version = "[^"]*"', "version", value
        )

        assert result == f"version = {json.dumps(value)}\n"
        assert json.loads(result.split(" = ", 1)[1].strip()) == value

    def test_missing_assignment_raises(self, tmp_path: Path) -> None:
        target = tmp_path / "pyproject.toml"
        target.write_text("name = 'no version here'\n")

        with pytest.raises(ValueError, match="Could not find"):
            update_version_module._substitute(
                target, r'^version = "[^"]*"', "version", "0.2.120"
            )


class TestCommandLine:
    """Exit codes and messages of the command line."""

    def _run(self, arg: str, cwd: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(_SCRIPT), arg],
            cwd=cwd,
            capture_output=True,
            text=True,
        )

    def test_rejects_a_bad_version_cleanly(self, repo: Path) -> None:
        result = self._run('0.2.119"', repo)

        assert result.returncode != 0
        assert "Traceback" not in result.stderr
        assert "Invalid version" in result.stderr
        assert result.stderr.strip().count("\n") == 0
        assert 'version = "0.2.119"' in (repo / "pyproject.toml").read_text()

    def test_accepts_a_real_version(self, repo: Path) -> None:
        result = self._run("0.2.120", repo)

        assert result.returncode == 0, result.stderr
        assert 'version = "0.2.120"' in (repo / "pyproject.toml").read_text()

    def test_check_accepts_and_changes_nothing(self, repo: Path) -> None:
        before = (repo / "pyproject.toml").read_text()

        result = subprocess.run(
            [sys.executable, str(_SCRIPT), "--check", "0.2.120"],
            cwd=repo,
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0, result.stderr
        assert (repo / "pyproject.toml").read_text() == before

    def test_check_rejects_a_bad_version(self, repo: Path) -> None:
        result = subprocess.run(
            [sys.executable, str(_SCRIPT), "--check", "0.2.119;"],
            cwd=repo,
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0
        assert "Invalid version" in result.stderr

    def test_check_with_no_version_is_a_usage_error(self, repo: Path) -> None:
        result = self._run("--check", repo)

        assert result.returncode != 0
        assert "Usage:" in result.stderr

    def test_usage_error_without_traceback(self, repo: Path) -> None:
        result = subprocess.run(
            [sys.executable, str(_SCRIPT)],
            cwd=repo,
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0
        assert "Traceback" not in result.stderr
        assert "Usage:" in result.stderr


@pytest.mark.skipif(
    not (_REPO_ROOT / ".github").is_dir(), reason="the sdist does not ship .github"
)
class TestReleaseWorkflows:
    """How the release workflows handle the version."""

    @staticmethod
    def _read(workflow: str) -> str:
        path = _REPO_ROOT / ".github" / "workflows" / workflow
        return path.read_text(encoding="utf-8")

    # generate-changelog.yml is left out: it puts the version in a prompt, not a
    # command, and runs after the publish job.
    @pytest.mark.parametrize(
        "workflow", ["build-and-publish.yml", "publish.yml", "pypi-quota-check.yml"]
    )
    def test_inputs_appear_only_as_whole_values(self, workflow: str) -> None:
        """Each input is a value of its own under env: or with:, never in a command."""
        lines = re.findall(
            r"^.*\$\{\{.*\binputs\..*$", self._read(workflow), flags=re.MULTILINE
        )

        for line in lines:
            assert re.fullmatch(
                r"\s*(?!run:)\w+: \$\{\{ (?:github\.event\.)?inputs\.\w+ \}\}", line
            ), line

    def test_wheel_build_and_publish_wait_for_the_version_check(self) -> None:
        text = self._read("build-and-publish.yml")

        assert re.search(r"^  build-wheels:\n    needs: check-version$", text, re.M)
        assert re.search(r"^  publish:\n    needs: build-wheels$", text, re.M)

    def test_main_check_runs_before_the_upload(self) -> None:
        text = self._read("build-and-publish.yml")

        check = text.index("git ls-remote origin refs/heads/main")
        assert check < text.index("twine upload --skip-existing")

    def test_wheel_build_gets_read_only_access(self) -> None:
        text = self._read("build-and-publish.yml")

        assert re.search(
            r"^  build-wheels:\n.*\n.*\n    permissions:\n      contents: read\n",
            text,
            re.M,
        )

    def test_auto_release_checks_the_version_before_using_it(self) -> None:
        text = self._read("auto-release.yml")

        check = text.index('update_version.py --check "$CURRENT"')
        assert check < text.index("read -ra PARTS")
