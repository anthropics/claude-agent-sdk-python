#!/usr/bin/env python3
"""Update the SDK version in pyproject.toml and src/claude_agent_sdk/_version.py.

Neither file changes unless the version matches VERSION_PATTERN.
"""

import json
import re
import sys
from pathlib import Path

# MAJOR.MINOR.PATCH, plus the optional PEP 440 suffixes PyPI accepts. Every version
# released so far is plain MAJOR.MINOR.PATCH; the suffixes are here so that a future
# 0.3.0rc1 is not refused on release day. Use fullmatch(), not match(): the pattern
# has no anchors.
VERSION_PATTERN = re.compile(
    r"[0-9]+\.[0-9]+\.[0-9]+"  # 0.2.119
    r"(?:(?:a|b|rc)[0-9]+)?"  # 0.3.0rc1  (PEP 440 pre-release)
    r"(?:\.post[0-9]+)?"  # 0.3.0.post1 (PEP 440 post-release)
    r"(?:\.dev[0-9]+)?"  # 0.3.0.dev1  (PEP 440 dev release)
)


def validate_version(version: str, *, source: str = "version") -> str:
    """Return ``version`` if it is a version this project could publish, else raise.

    Surrounding whitespace is stripped first. Interior whitespace is rejected.

    Args:
        version: The candidate version string.
        source: Where the value came from, used in the error message.

    Returns:
        The stripped, validated version.

    Raises:
        ValueError: If ``version`` does not match VERSION_PATTERN in full.
    """
    candidate = version.strip()

    if VERSION_PATTERN.fullmatch(candidate):
        return candidate

    # Tags carry a leading "v" but the version does not, so this is the likeliest
    # typo. It is not corrected here, so a release never uses a value other than the
    # one entered.
    if candidate[:1] in ("v", "V") and VERSION_PATTERN.fullmatch(candidate[1:]):
        raise ValueError(
            f"Invalid {source}: {version!r}. "
            f"Did you mean {candidate[1:]!r}? (no leading 'v')"
        )

    raise ValueError(
        f"Invalid {source}: {version!r}. "
        f"Expected a version matching {VERSION_PATTERN.pattern}"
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
    if len(sys.argv) != 2:
        sys.exit("Usage: python scripts/update_version.py <version>")

    try:
        update_version(sys.argv[1])
    except ValueError as exc:
        sys.exit(str(exc))
