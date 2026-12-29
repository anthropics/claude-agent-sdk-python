#!/usr/bin/env python3
"""Update the SDK version in pyproject.toml and src/claude_agent_sdk/_version.py.

Neither file changes unless the version matches VERSION_PATTERN. With --check, the
version is checked and no file changes.
"""

import json
import re
import sys
from pathlib import Path

# A number with no leading zeros: a wheel's file name drops them, so 0.2.0182 would
# build as 0.2.182.
_NUMBER = r"(?:0|[1-9][0-9]*)"

# MAJOR.MINOR.PATCH, plus the optional PEP 440 suffixes PyPI accepts. Every version
# released so far is plain MAJOR.MINOR.PATCH; the suffixes are here so that a future
# 0.3.0rc1 is not refused on release day. Use fullmatch(), not match(): the pattern
# has no anchors.
VERSION_PATTERN = re.compile(
    rf"{_NUMBER}\.{_NUMBER}\.{_NUMBER}"  # 0.2.119
    rf"(?:(?:a|b|rc){_NUMBER})?"  # 0.3.0rc1  (PEP 440 pre-release)
    rf"(?:\.post{_NUMBER})?"  # 0.3.0.post1 (PEP 440 post-release)
    rf"(?:\.dev{_NUMBER})?"  # 0.3.0.dev1  (PEP 440 dev release)
)


def validate_version(version: str, *, source: str = "version") -> str:
    """Return ``version`` if it is a version this project could publish, else raise.

    Whitespace around the value is invalid, because the release workflows also use
    the raw value for the tag and the commit message.

    Args:
        version: The candidate version string.
        source: Where the value came from, used in the error message.

    Returns:
        The validated version, unchanged.

    Raises:
        ValueError: If ``version`` does not match VERSION_PATTERN in full.
    """
    if VERSION_PATTERN.fullmatch(version):
        return version

    # Tags carry a leading "v" but the version does not, so this is the likeliest
    # typo. It is not corrected here, so a release never uses a value other than the
    # one entered.
    if version[:1] in ("v", "V") and VERSION_PATTERN.fullmatch(version[1:]):
        raise ValueError(
            f"Invalid {source}: {version!r}. "
            f"Did you mean {version[1:]!r}? (no leading 'v')"
        )

    raise ValueError(
        f"Invalid {source}: {version!r}. Expected a version like 0.2.183 or 0.3.0rc1."
    )


def _substitute(path: Path, pattern: str, assignment: str, version: str) -> str:
    """Return ``path``'s text with ``assignment``'s version literal set to ``version``.

    json.dumps() writes a quoted literal that is valid in both TOML and Python.

    Raises:
        ValueError: If ``pattern`` does not match.
    """
    content = path.read_text()
    literal = f"{assignment} = {json.dumps(version)}"
    new_content, count = re.subn(
        pattern,
        # A callable, so that re.sub() does not process backslashes in the value.
        lambda _match: literal,
        content,
        count=1,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise ValueError(f"Could not find a {assignment!r} assignment in {path}")
    return new_content


def update_version(new_version: str) -> None:
    """Validate ``new_version`` and write it into pyproject.toml and _version.py."""
    version = validate_version(new_version)

    pyproject_path = Path("pyproject.toml")
    version_path = Path("src/claude_agent_sdk/_version.py")

    # Compute both substitutions before writing either, so a missing assignment in
    # the second file cannot leave the first one already rewritten.
    pyproject_content = _substitute(
        pyproject_path, r'^version = "[^"]*"', "version", version
    )
    version_content = _substitute(
        version_path, r'^__version__ = "[^"]*"', "__version__", version
    )

    pyproject_path.write_text(pyproject_content)
    print(f"Updated pyproject.toml to version {version}")

    version_path.write_text(version_content)
    print(f"Updated _version.py to version {version}")


if __name__ == "__main__":
    args = sys.argv[1:]
    check_only = args[:1] == ["--check"]
    if check_only:
        args = args[1:]
    if len(args) != 1:
        sys.exit(
            "Usage: python scripts/update_version.py [--check] <version>  "
            "(--check changes no files)"
        )

    try:
        if check_only:
            validate_version(args[0])
        else:
            update_version(args[0])
    except ValueError as exc:
        sys.exit(str(exc))
