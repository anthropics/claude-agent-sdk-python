"""Subprocess transport implementation using Claude Code CLI."""

import asyncio
import atexit
import contextvars
import json
import logging
import os
import platform
import re
import shutil
import signal
import sys
from collections.abc import AsyncIterable, AsyncIterator, Callable
from contextlib import suppress
from functools import partial
from pathlib import Path
from subprocess import PIPE
from threading import Thread
from typing import Any, TypeVar, cast

import anyio
import sniffio
from anyio.abc import Process
from anyio.streams.text import TextReceiveStream, TextSendStream

from ..._cli_version import __cli_version__
from ..._errors import CLIConnectionError, CLINotFoundError, ProcessError
from ..._errors import CLIJSONDecodeError as SDKJSONDecodeError
from ..._version import __version__
from ...types import (
    _SKILLS_ALL,
    ClaudeAgentOptions,
    SystemPromptCustom,
    SystemPromptFile,
    SystemPromptPreset,
)
from .._client_app import (
    DERIVED_CLIENT_APP_ENV,
    EXPLICIT_CLIENT_APP_ENV,
    derive_client_app,
)
from .._task_compat import TaskHandle, spawn_detached
from . import Transport

if sys.platform == "linux":
    from ._loop_watch import stop_when_loop_closes

_T = TypeVar("_T")

logger = logging.getLogger(__name__)

_DEFAULT_MAX_BUFFER_SIZE = 1024 * 1024  # 1MB buffer limit
MINIMUM_CLAUDE_CODE_VERSION = "2.0.0"
# First Claude Code version that honors `client_composed` on user messages,
# which `ClaudeAgentOptions.verbatim_prompts` relies on.
VERBATIM_PROMPTS_MINIMUM_CLAUDE_CODE_VERSION = "2.1.248"
# First Claude Code version that keeps the derived app label from shell commands,
# hooks and MCP and LSP servers; an older one passes the variable on to them,
# where it can reach a request on any login. Above every release until one does,
# so no label is derived before then.
DERIVED_CLIENT_APP_MINIMUM_CLAUDE_CODE_VERSION = "999.0.0"
# What the bundled CLI reported at build time, written beside it by
# scripts/download_cli.py, which holds the same name: change them together.
_BUNDLED_CLI_VERSION_FILE = "claude.version"
# How long close() waits for the CLI to exit on its own once its stdin is
# closed, before it sends SIGTERM.
_EXIT_GRACE_SECONDS = 5
# Asks the CLI for `session_state_changed` frames marked `sdk_host_only`, which
# Query reads to tell when the run is over and keeps out of the caller's
# stream (see Query._read_messages). CLIs that predate it send no frames.
_SDK_READS_SESSION_STATE_ENV = "CLAUDE_CODE_SDK_READS_SESSION_STATE"

# cmd.exe metacharacters (plus the quote character cmd.exe uses to toggle
# its quoting state, and "!", which expands like "%" when delayed expansion
# is enabled). subprocess.list2cmdline quotes arguments for the MSVCRT argv
# rules only -- it adds quotes only around whitespace -- so in a
# whitespace-free argument these characters reach a cmd.exe command line
# verbatim. See _reject_windows_batch_cli / _reject_windows_cmd_metacharacters.
_CMD_EXE_METACHARACTERS = '&|<>^%!"'

# Lists in a sandbox block, by dotted path, that the sandbox option adds to
# instead of replacing: the settings' entries come first, then the option's,
# with repeated strings dropped. The option's value replaces every other list,
# since combining an allow-list, `excludedCommands` or an `ignoreViolations`
# entry's list would allow, exempt or hide more than the option chose.
_SANDBOX_COMBINED_LISTS = frozenset(
    {
        "filesystem.denyRead",
        "filesystem.denyWrite",
        "network.deniedDomains",
        "credentials.files",
        "credentials.envVars",
    }
)

# Nested objects in a sandbox block that the sandbox option replaces whole
# instead of merging key by key. Each describes one ripgrep command or one
# certificate and key pair, so mixing halves from two places would run one
# side's command with the other side's arguments, or pair one side's
# certificate with the other side's key.
_SANDBOX_REPLACED_WHOLE = frozenset({"ripgrep", "network.tlsTerminate"})


def _without_none(value: Any) -> Any:
    """Copy a value from the sandbox option, leaving out every None.

    None means "not set" for every key in the option, at any depth, and a
    None list entry is dropped too. Tuples become lists, so the merge rules
    apply to them.
    """
    if isinstance(value, dict):
        return {k: _without_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [_without_none(item) for item in value if item is not None]
    return value


def _combine_sandbox_lists(base: list[Any], option: list[Any]) -> list[Any]:
    """Return ``base`` followed by ``option``, dropping repeated strings.

    Other entries, such as credential dicts, are all kept.
    """
    combined: list[Any] = []
    seen: set[str] = set()
    for entry in [*base, *option]:
        if isinstance(entry, str):
            if entry in seen:
                continue
            seen.add(entry)
        combined.append(entry)
    return combined


def _merge_sandbox_block(
    base: Any, option: dict[str, Any], path: str = ""
) -> dict[str, Any]:
    """Merge the sandbox option over the settings' ``sandbox`` block.

    Nested dicts merge key by key, except the ones in _SANDBOX_REPLACED_WHOLE.
    Any other key the option sets replaces the settings' value, except the
    lists in _SANDBOX_COMBINED_LISTS, which are combined. Keys the option
    leaves out keep the settings' value. A ``base`` that is not a dict counts
    as empty.
    """
    merged: dict[str, Any] = dict(base) if isinstance(base, dict) else {}
    for key, value in option.items():
        key_path = f"{path}.{key}" if path else key
        existing = merged.get(key)
        if (
            key_path in _SANDBOX_COMBINED_LISTS
            and isinstance(existing, list)
            and isinstance(value, list)
        ):
            merged[key] = _combine_sandbox_lists(existing, value)
        elif (
            isinstance(existing, dict)
            and isinstance(value, dict)
            and key_path not in _SANDBOX_REPLACED_WHOLE
        ):
            merged[key] = _merge_sandbox_block(existing, value, key_path)
        else:
            merged[key] = value
    return merged


def _merge_sandbox_settings(base: Any, sandbox: dict[str, Any]) -> dict[str, Any]:
    """Combine the settings' ``sandbox`` block with the sandbox option.

    ``sandbox`` is the caller's dict and is not changed; ``base`` was parsed
    for this call, so it may be changed.
    """
    option = _without_none(sandbox)
    merged = _merge_sandbox_block(base, option)

    option_filesystem = option.get("filesystem")
    credentials = option.get("credentials")
    files = credentials.get("files") if isinstance(credentials, dict) else None
    # Entries with mode "mask" count too: Claude Code denies reads instead when
    # it can't mask the path, such as a directory, a glob or a binary file.
    configures_filesystem = "filesystem" in option or (
        isinstance(files, list) and len(files) > 0
    )
    sets_disabled = (
        isinstance(option_filesystem, dict) and "disabled" in option_filesystem
    )
    merged_filesystem = merged.get("filesystem")
    # Claude Code would otherwise turn off filesystem isolation and its denies.
    if (
        configures_filesystem
        and not sets_disabled
        and isinstance(merged_filesystem, dict)
        and merged_filesystem.get("disabled") is True
    ):
        del merged_filesystem["disabled"]

    option_network = option.get("network")
    merged_network = merged.get("network")
    if isinstance(option_network, dict) and isinstance(merged_network, dict):
        denied = option_network.get("deniedDomains")
        # Traffic to the settings' own proxy would otherwise skip these lists.
        if (
            "allowedDomains" in option_network
            or (isinstance(denied, list) and len(denied) > 0)
            or option_network.get("strictAllowlist") is True
        ):
            for port in ("httpProxyPort", "socksProxyPort"):
                if port not in option_network:
                    merged_network.pop(port, None)

    return merged


# Track live CLI subprocesses so we can terminate them when the parent Python
# process exits. This mirrors the TypeScript SDK's parent-exit cleanup and
# prevents orphaned `claude` processes from leaking when callers crash or exit
# before awaiting close().
_ACTIVE_CHILDREN: set[Process] = set()


# What to call when Python exits, after the CLIs are told to stop, and the pid of the
# process that asked; see call_at_exit().
_at_exit: list[tuple[int, Callable[[], None]]] = []


def _kill_active_children() -> None:
    for p in list(_ACTIVE_CHILDREN):
        with suppress(Exception):
            p.send_signal(signal.SIGTERM)  # On Windows anyio maps this to terminate()
    _ACTIVE_CHILDREN.clear()
    while _at_exit:
        owner, call = _at_exit.pop()
        if owner == os.getpid():  # Not in a forked process.
            with suppress(Exception):
                call()


atexit.register(_kill_active_children)


def call_at_exit(call: Callable[[], None]) -> None:
    """Call `call` when Python exits, after the CLIs are told to stop, or now if
    Python is exiting already."""
    if sys.is_finalizing():
        call()
    else:
        _at_exit.append((os.getpid(), call))


def _known_to_have_exited(pid: int) -> bool:
    """Whether the CLI with this pid has exited, without reaping it or needing a loop."""
    if sys.platform == "win32":
        return False  # os.kill() would end it there.
    if hasattr(os, "waitid"):  # Not on macOS before Python 3.13.
        try:
            # WNOWAIT leaves the CLI to be reaped by asyncio or the loop watch.
            flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
            return os.waitid(os.P_PID, pid, flags) is not None
        except ChildProcessError:
            return True  # Reaped already, by asyncio or the loop watch.
        except OSError:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:
        pass
    return False


def _open_process_kills_on_error() -> bool:
    """Whether an Exception or GeneratorExit from anyio.open_process() means it left no
    CLI running. True on asyncio's own event loops (not uvloop) from Python 3.13 on,
    which kill a CLI they started before raising, even once the loop is closed, unless
    they couldn't start the thread or open the file descriptor that watches it."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:  # Not on asyncio.
        return False
    return sys.version_info >= (3, 13) and isinstance(loop, asyncio.BaseEventLoop)


async def _in_thread(func: Callable[[], _T]) -> _T:
    """Run a blocking call in a thread, as anyio.to_thread.run_sync() does.

    On asyncio it starts a thread of its own. anyio up to 4.14 keeps the task that
    run_until_complete() runs, and with it the session, after the loop is closed. The
    loop's default executor refuses work once the main thread has ended, and the app's
    own calls can fill it.
    """
    if sniffio.current_async_library() != "asyncio":
        return await anyio.to_thread.run_sync(func)
    loop = asyncio.get_running_loop()
    done: asyncio.Future[_T] = loop.create_future()
    context = contextvars.copy_context()

    def settle(result: Any, error: BaseException | None) -> None:
        if done.cancelled():
            return
        if error is not None:
            done.set_exception(error)
        else:
            done.set_result(result)

    def run() -> None:
        try:
            outcome = partial(settle, context.run(func), None)
        # BaseException too: SystemExit, say, must reach connect(), or it would hang.
        except BaseException as error:
            outcome = partial(settle, None, error)
        with suppress(RuntimeError):  # The loop was closed in the meantime.
            loop.call_soon_threadsafe(outcome)

    Thread(target=run, daemon=True).start()
    return await done


# Parentheses and commas are delimiters to the --allowedTools tokenizer;
# control characters (C0, DEL, C1) never appear in a skill directory name.
# U+FEFF is here rather than with the whitespace check below because the
# CLI trims it as whitespace and Python's str.strip() does not.
_SKILL_NAME_INVALID_CHARS = re.compile(r"[(),\x00-\x1f\x7f-\x9f\ufeff]")

# Every surrogate in a Python str is unpaired by construction: a well-formed
# astral character is a single code point, not a pair.
_SURROGATE_RE = re.compile("[\ud800-\udfff]")


def _reject_non_list_skills(skills: object) -> None:
    """Reject values other than a list or "all".

    A string iterates as characters, and any other iterable builds rules
    here but is dropped from the initialize request, which installs no
    skill filter at all.
    """
    if isinstance(skills, list) or skills == _SKILLS_ALL:
        return
    suggestion = f" Did you mean [{skills!r}]?" if isinstance(skills, str) else ""
    raise TypeError(
        "ClaudeAgentOptions.skills must be a list of skill names or"
        f' "all", got {skills!r}.{suggestion}'
    )


def _validate_skill_name(name: str) -> None:
    """Reject skill names that cannot ride safely in a ``Skill(name)`` rule.

    Names from ``options.skills`` are formatted into the ``--allowedTools``
    value, which the CLI splits into rules on commas and spaces outside
    parentheses. That tokenizer does not honor escape sequences -- escaping
    exists only in the per-rule grammar, applied after splitting -- so a
    name carrying a delimiter cannot be passed through reliably: what it
    tokenizes into depends on what surrounds it.

    Names that tokenize cleanly but can never match the listed skill are
    rejected too, so a dead rule fails loudly here instead of silently
    granting nothing. Each check below states its own reason.
    """
    if not isinstance(name, str):
        raise TypeError(
            f"Skill names must be strings, got {type(name).__name__}: {name!r}"
        )
    if not name.strip():
        raise ValueError("Skill names must be non-empty strings")
    if _SURROGATE_RE.search(name):
        raise ValueError(
            f"Invalid skill name {name!r}: contains a surrogate code point,"
            " which can never match a skill the CLI discovered."
        )
    if name != name.strip():
        raise ValueError(
            f"Invalid skill name {name!r}: leading or trailing whitespace"
            " can never match — the Skill tool trims the invoked name."
        )
    if _SKILL_NAME_INVALID_CHARS.search(name):
        raise ValueError(
            f"Invalid skill name {name!r}: parentheses, commas, control"
            " characters, and byte-order marks are not allowed. Names match"
            " the skill's directory name, or 'plugin:skill' for"
            " plugin-qualified skills."
        )
    if name == "*":
        raise ValueError(
            "Invalid skill name '*': use skills=\"all\" to enable every skill."
        )
    if name.endswith(":*") or name.endswith(" *"):
        raise ValueError(
            f"Invalid skill name {name!r}: wildcard-suffix names are not"
            " allowed; list each skill by its exact name."
        )
    if name.startswith("/"):
        raise ValueError(
            f"Invalid skill name {name!r}: skill names may not start with"
            " '/'. The skills option takes the canonical name, not the"
            " slash-command form."
        )
    if "\\\\" in name:
        raise ValueError(
            f"Invalid skill name {name!r}: consecutive backslashes are not"
            " allowed — the per-rule parser collapses them, so the rule"
            " would name a different skill."
        )
    if name.endswith("\\"):
        raise ValueError(
            f"Invalid skill name {name!r}: names may not end with an"
            " unpaired backslash."
        )


class _LineFramer:
    """Reassembles complete lines from a stream that yields arbitrary chunks.

    anyio's TextReceiveStream yields CHUNKS (one per receive() call, up to 64KiB
    on the asyncio backend), not lines, so a large line spans several chunks and
    a chunk boundary can fall anywhere — including inside a JSON string value.
    Splitting on "\\n" and never stripping a chunk is what keeps whitespace at
    the seam intact.
    """

    def __init__(self) -> None:
        # Only ever holds fragments of the line currently being received, none
        # of which contain a newline. Accumulating in a list and joining once a
        # newline arrives is O(total) without relying on CPython's in-place
        # `str +=` realloc optimization, which other implementations lack.
        self._pending: list[str] = []
        self.pending_len = 0

    def push(self, chunk: str) -> list[str]:
        """Add a chunk, returning any lines it completed."""
        self._pending.append(chunk)
        self.pending_len += len(chunk)
        if "\n" not in chunk:
            return []

        *lines, tail = "".join(self._pending).split("\n")
        self._pending, self.pending_len = [tail], len(tail)
        return lines

    def flush(self) -> str:
        """Take the trailing partial line, if any."""
        line = "".join(self._pending)
        self._pending, self.pending_len = [], 0
        return line


def _parse_stdout_line(line: str) -> dict[str, Any] | None:
    """Parse one complete line of the CLI's NDJSON stdout.

    Returns None for lines that carry no message: blank lines, and non-JSON
    output such as ``[SandboxDebug] ...`` that some CLI builds write to stdout
    (#347). A line that looks like JSON but does not parse is corrupt — with
    proper line framing there is no later data that could complete it — so it
    raises rather than silently dropping a message.
    """
    # `line` is a complete line, so surrounding whitespace (e.g. the "\r" of a
    # CRLF) is meaningless. Only chunks must never be stripped.
    line = line.strip()
    if not line:
        return None
    if not line.startswith("{"):
        logger.debug("Skipping non-JSON line from CLI stdout: %s", line[:200])
        return None

    try:
        data: dict[str, Any] = json.loads(line)
    except json.JSONDecodeError as e:
        raise SDKJSONDecodeError(line, e) from e
    return data


def _argument_text(flag: str, value: object) -> str:
    """Return the text of flag's value, as it would be as an argument of its own.

    A str subclass gives its own characters and a path or bytes its file-system
    text, where str() or an f-string can give Class.NAME or a repr. None raises:
    an option that reaches this point needs a value. A container raises too:
    the CLI would take its repr as the value.
    """
    if value is None:
        raise CLIConnectionError(
            f"The value for {flag} is None. "
            "Set it to a string or path, or remove the option."
        )
    if isinstance(value, (dict, list, tuple, set)):
        raise CLIConnectionError(
            f"The value for {flag} is a {type(value).__name__}. "
            "Set it to a string or path."
        )
    if isinstance(value, (bytes, os.PathLike)):
        value = os.fsdecode(value)
    return str.__str__(value) if isinstance(value, str) else str(value)


def _flag_with_value(flag: str, value: object) -> str:
    """Return flag and value as one ``--flag=value`` argument.

    For an option the CLI declares with a value, everything after the first
    ``=`` is that value, even when it is empty, begins with dashes or looks
    like another option.
    """
    return flag + "=" + _argument_text(flag, value)


def _flag_and_value(flag: str, value: object) -> list[str]:
    """Return an option and its value as one argument or two.

    A value that begins with "-" goes out as one ``--flag=value`` argument,
    so the CLI cannot read it as an option. Any other value goes out as two.
    A container goes out as its str(), which extra_args callers may rely on.
    """
    if isinstance(value, (dict, list, tuple, set)):
        value = str(value)
    text = _argument_text(flag, value)
    if text.startswith("-"):
        return [_flag_with_value(flag, text)]
    return [flag, text]


class SubprocessCLITransport(Transport):
    """Subprocess transport using Claude Code CLI."""

    def __init__(
        self,
        prompt: str | AsyncIterable[dict[str, Any]],
        options: ClaudeAgentOptions,
    ):
        self._prompt = prompt
        # Always use streaming mode internally (matching TypeScript SDK)
        # This allows agents and other large configs to be sent via initialize request
        self._is_streaming = True
        self._options = options
        self._cli_path: str | None = (
            str(options.cli_path) if options.cli_path is not None else None
        )
        self._cwd = str(options.cwd) if options.cwd else None
        self._process: Process | None = None
        self._stdout_stream: TextReceiveStream | None = None
        self._stdin_stream: TextSendStream | None = None
        self._stderr_stream: TextReceiveStream | None = None
        self._stderr_task: TaskHandle | None = None
        self._ready = False
        self._exit_error: Exception | None = None  # Track process exit errors
        self._max_buffer_size = (
            options.max_buffer_size
            if options.max_buffer_size is not None
            else _DEFAULT_MAX_BUFFER_SIZE
        )
        self._end_loop_watch: Callable[[], None] = lambda: None
        # When a close that has begun stops waiting for the CLI to finish by itself.
        self._grace_ends: float | None = None
        self._warned_stopping = False
        # Set when connect() begins to start the CLI.
        self._spawning = False
        # Functions the loop watch calls once the CLI has exited, if the loop was closed
        # first. None while the loop isn't watched.
        self._after_exit: list[Callable[[], None]] | None = None
        self._write_lock: anyio.Lock = anyio.Lock()
        self._version_checked = bool(
            os.environ.get("CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK")
        )

    def _find_cli(self) -> str:
        """Find Claude Code CLI binary."""
        # First, check for bundled CLI
        bundled_cli = self._find_bundled_cli()
        if bundled_cli:
            logger.info(f"Using bundled Claude Code CLI: {bundled_cli}")
            return bundled_cli

        # Fall back to system-wide search
        if platform.system() == "Windows":
            # Only a native claude.exe: CreateProcess can't run an extensionless
            # wrapper script, and connect() refuses npm's claude.cmd shim. And
            # only in absolute PATH entries: shutil.which() would search the
            # working directory first.
            for directory in map(Path, os.environ.get("PATH", "").split(os.pathsep)):
                exe = directory / "claude.exe"
                # Path.is_file() raises on an unreadable directory
                if directory.is_absolute() and os.path.isfile(exe):  # noqa: PTH113
                    return str(exe)
            locations = [Path.home() / ".local/bin/claude.exe"]
        elif cli := shutil.which("claude"):
            return cli
        else:
            locations = [
                Path.home() / ".npm-global/bin/claude",
                Path("/usr/local/bin/claude"),
                Path.home() / ".local/bin/claude",
                Path.home() / "node_modules/.bin/claude",
                Path.home() / ".yarn/bin/claude",
                Path.home() / ".claude/local/claude",
            ]

        for path in locations:
            if path.exists() and path.is_file():
                return str(path)

        if platform.system() == "Windows":
            # npm's Windows install is a claude.cmd shim, which connect()
            # refuses (_reject_windows_batch_cli), so do not recommend it.
            raise CLINotFoundError(
                "Claude Code not found. Install the native claude.exe with "
                "(PowerShell):\n"
                "  irm https://claude.ai/install.ps1 | iex\n"
                "\nOr install the claude-agent-sdk wheel for a platform that "
                "bundles claude.exe (e.g. Windows x64), or provide the path to "
                "a claude.exe via ClaudeAgentOptions:\n"
                "  ClaudeAgentOptions(cli_path='C:\\\\path\\\\to\\\\claude.exe')\n"
                "\n(npm install -g @anthropic-ai/claude-code produces a claude.cmd "
                "shim, which this SDK refuses to run on Windows.)"
            )
        raise CLINotFoundError(
            "Claude Code not found. Install with:\n"
            "  npm install -g @anthropic-ai/claude-code\n"
            "\nIf already installed locally, try:\n"
            '  export PATH="$HOME/node_modules/.bin:$PATH"\n'
            "\nOr provide the path via ClaudeAgentOptions:\n"
            "  ClaudeAgentOptions(cli_path='/path/to/claude')"
        )

    def _find_bundled_cli(self) -> str | None:
        """Find bundled CLI binary if it exists."""
        # Determine the CLI binary name based on platform
        cli_name = "claude.exe" if platform.system() == "Windows" else "claude"

        # Get the path to the bundled CLI
        # The _bundled directory is in the same package as this module
        bundled_path = Path(__file__).parent.parent.parent / "_bundled" / cli_name

        if bundled_path.exists() and bundled_path.is_file():
            return str(bundled_path)

        return None

    @staticmethod
    def _is_windows_batch_cli(cli_path: str) -> bool:
        """Whether cli_path names a .bat/.cmd batch script on Windows.

        Always False off Windows. See _reject_windows_batch_cli for why
        spawning such a script is refused.
        """
        if platform.system() != "Windows":
            return False
        # Deliberately NOT pathlib: PureWindowsPath and PurePosixPath parse
        # several of the cases below differently (".cmd" has suffix ".cmd"
        # on POSIX but "" on Windows), and the tests run on POSIX CI while
        # the code runs on Windows. Plain string logic behaves identically
        # on both.
        #
        # Classify EVERY path component, not only the final one. Win32 opens
        # a path after lexical normalization -- "." / ".." collapsing,
        # repeated separators, and position-dependent trailing dot/space
        # trimming (a middle ".. " or "..." stays a literal name while a
        # final one trims to ".." or vanishes) -- and any attempt to
        # re-derive the effective final component here is a race against
        # that ruleset: get one rule slightly wrong and a spelling such as
        # "claude.cmd\\...\\.." resolves to claude.cmd on Windows while the
        # simulation lands on some other name. Refusing whenever ANY
        # component carries a batch extension closes that whole class
        # outright, because every normalization trick still has to spell
        # the .bat/.cmd component somewhere in the string. It costs
        # nothing legitimate: no real claude.exe lives beneath a directory
        # named like a batch file.
        #
        # Within a component, Win32 finds the extension with a last-dot
        # scan over the WHOLE component, stream spec included --
        # "claude:evil.cmd" has extension ".cmd" -- while an NTFS stream
        # spec also opens its base file -- "claude.cmd:stream" opens
        # claude.cmd -- and a drive prefix ("C:claude.cmd") rides in the
        # same component. Splitting each component on ":" covers all of
        # these: colons cannot appear in real file names, so no legitimate
        # segment is over-refused. Trailing dots and spaces, which Windows
        # strips at path resolution, are stripped per segment (the same
        # normalization Rust's CVE-2024-24576 fix applies), and a bare
        # ".cmd" counts as a batch extension (as Win32 PathFindExtension
        # treats it, and pathlib does not).
        return any(
            segment.rstrip(". ").lower().endswith((".bat", ".cmd"))
            for component in cli_path.replace("\\", "/").split("/")
            for segment in component.split(":")
        )

    @staticmethod
    def _reject_windows_batch_cli(cli_path: str) -> None:
        """Refuse to execute a .bat/.cmd script as the CLI on Windows.

        Windows has no shebang mechanism: CreateProcess runs batch scripts
        by silently rewriting the spawn into a 'cmd.exe /c' invocation, and
        cmd.exe re-parses the whole command line at execution time.
        subprocess.list2cmdline quotes arguments for the MSVCRT argv rules
        only, not for cmd.exe, so cmd.exe metacharacters inside an argument
        value -- for example a session title passed to --resume -- reach
        cmd.exe unescaped and can execute injected commands. Reliable
        escaping for cmd.exe does not exist (%VAR% expands even inside
        double quotes), so spawning a batch script with runtime-provided
        arguments cannot be made safe. Refusing is the same remediation
        Node.js shipped for this vulnerability class (CVE-2024-27980,
        "BatBadBut").

        _find_cli never returns one on Windows, so this applies to an
        explicit cli_path, such as npm's claude.cmd shim. The alternatives
        in the error message avoid cmd.exe entirely.
        """
        if not SubprocessCLITransport._is_windows_batch_cli(cli_path):
            return
        raise CLIConnectionError(
            f"Refusing to execute batch script {cli_path!r}: Windows runs "
            ".bat/.cmd files via cmd.exe, which can execute commands "
            "injected through CLI arguments, and no reliable escaping for "
            "cmd.exe exists. Use a native claude executable instead: "
            "install Claude Code natively "
            "(irm https://claude.ai/install.ps1 | iex), point "
            "ClaudeAgentOptions(cli_path=...) at a claude.exe, or install "
            "the claude-agent-sdk wheel for a platform that bundles "
            "claude.exe (e.g. Windows x64)."
        )

    @staticmethod
    def _reject_windows_cmd_metacharacters(option_name: str, value: object) -> None:
        """Defense in depth for Windows: reject cmd.exe metacharacters.

        With batch-script spawning refused (_reject_windows_batch_cli),
        these characters are harmless: list2cmdline quotes correctly for
        native executables. They are rejected anyway so that resume /
        session_id / resume_session_at / resume_drops_turn values, which
        applications commonly take from external input, stay inert even
        if a cmd.exe hop is ever reintroduced between the SDK and the
        CLI. No format is imposed beyond this
        (resume values may be arbitrary session titles, not only UUIDs),
        and POSIX behavior is unchanged.
        """
        if platform.system() != "Windows":
            return
        text = _argument_text(option_name, value)
        bad = sorted({c for c in text if c in _CMD_EXE_METACHARACTERS or c in "\r\n"})
        if bad:
            raise ValueError(
                f"{option_name} value {value!r} contains characters that "
                f"are unsafe to pass on a Windows command line: {bad!r}"
            )

    def _build_settings_value(self) -> str | None:
        """Build the --settings value, merging sandbox settings in if provided.

        Settings that can't be loaded raise: launching without them would drop
        the caller's permission rules and hooks.

        With sandbox set, ``extra_args["settings"]`` is used when ``settings`` is
        unset, and _build_command does not send it as a flag of its own: Claude
        Code reads only the last --settings flag, so a second one would replace
        this value.
        """
        settings = self._options.settings
        sandbox = self._options.sandbox
        if sandbox is None:
            return settings
        if settings is None:
            settings = self._options.extra_args.get("settings")

        settings_obj: dict[str, Any] = {}
        try:
            if settings is not None:
                settings = str(settings).strip()  # extra_args may hold a Path
                if not (settings.startswith("{") and settings.endswith("}")):
                    # A file path. Read it as the CLI does: relative to its cwd,
                    # and with or without a BOM.
                    path = Path(self._cwd or "") / settings
                    settings = path.read_text(encoding="utf-8-sig")
                parsed = json.loads(settings)
                if not isinstance(parsed, dict):
                    raise TypeError(f"{path} must contain a JSON object")
                settings_obj = parsed
            settings_obj["sandbox"] = _merge_sandbox_settings(
                settings_obj.get("sandbox"), cast(dict[str, Any], sandbox)
            )
        except OSError as e:
            if "{" in str(settings):
                # Probably malformed inline JSON, which can hold secrets. The
                # original error quotes it as the file name, so leave that out.
                raise CLIConnectionError(
                    f"Failed to load settings: {e.strerror}"
                ) from None
            raise CLIConnectionError(f"Failed to load settings: {e}") from e
        except (ValueError, TypeError) as e:
            raise CLIConnectionError(f"Failed to load settings: {e}") from e
        return json.dumps(settings_obj)

    def _apply_skills_defaults(
        self,
    ) -> tuple[list[str], list[str] | None]:
        """Compute effective allowed_tools and setting_sources for skills.

        When ``options.skills`` is ``"all"``, injects the bare ``Skill`` tool;
        when it is a list, injects ``Skill(name)`` for each entry. In either
        case ``setting_sources`` defaults to ``["user", "project"]`` when
        unset so the CLI discovers installed skills without the caller having
        to wire up both options manually. ``None`` is a no-op.

        Each listed skill name is validated before being formatted into a
        rule; see :func:`_validate_skill_name`.

        Does not mutate the original options object.
        """
        allowed_tools: list[str] = list(self._options.allowed_tools)
        setting_sources: list[str] | None = (
            list(self._options.setting_sources)
            if self._options.setting_sources is not None
            else None
        )

        skills = self._options.skills
        if skills is None:
            return allowed_tools, setting_sources
        _reject_non_list_skills(skills)

        if skills == _SKILLS_ALL:
            if "Skill" not in allowed_tools:
                allowed_tools.append("Skill")
        else:
            for name in skills:
                _validate_skill_name(name)
                pattern = f"Skill({name})"
                if pattern not in allowed_tools:
                    allowed_tools.append(pattern)

        if setting_sources is None:
            setting_sources = ["user", "project"]

        return allowed_tools, setting_sources

    def _build_command(self) -> list[str]:
        """Build CLI command with arguments.

        Option values go out as one ``--flag=value`` argument, except the
        fixed ``stream-json`` values and where a comment below says why not.
        """
        if self._cli_path is None:
            raise CLINotFoundError("CLI path not resolved. Call connect() first.")
        cmd = [self._cli_path, "--output-format", "stream-json", "--verbose"]

        if self._options.system_prompt is None:
            cmd.append(_flag_with_value("--system-prompt", ""))
        elif isinstance(self._options.system_prompt, str):
            cmd.append(_flag_with_value("--system-prompt", self._options.system_prompt))
        else:
            sp = self._options.system_prompt
            if sp.get("type") == "file":
                cmd.append(
                    _flag_with_value(
                        "--system-prompt-file", cast(SystemPromptFile, sp)["path"]
                    )
                )
            elif sp.get("type") == "custom":
                cmd.append(
                    _flag_with_value(
                        "--system-prompt", cast(SystemPromptCustom, sp)["prompt"]
                    )
                )
            elif sp.get("type") == "preset" and "append" in sp:
                cmd.append(
                    _flag_with_value(
                        "--append-system-prompt", cast(SystemPromptPreset, sp)["append"]
                    )
                )

        # Handle tools option (base set of tools)
        if self._options.tools is not None:
            tools = self._options.tools
            if isinstance(tools, list):
                # An empty list gives "--tools=", which disables all tools
                cmd.append(_flag_with_value("--tools", ",".join(tools)))
            else:
                # Preset object - 'claude_code' preset maps to 'default'
                cmd.append(_flag_with_value("--tools", "default"))

        effective_allowed_tools, effective_setting_sources = (
            self._apply_skills_defaults()
        )

        if effective_allowed_tools:
            cmd.append(
                _flag_with_value("--allowedTools", ",".join(effective_allowed_tools))
            )

        if self._options.max_turns:
            cmd.append(_flag_with_value("--max-turns", str(self._options.max_turns)))

        if self._options.max_budget_usd is not None:
            cmd.append(
                _flag_with_value("--max-budget-usd", str(self._options.max_budget_usd))
            )

        if self._options.disallowed_tools:
            cmd.append(
                _flag_with_value(
                    "--disallowedTools", ",".join(self._options.disallowed_tools)
                )
            )

        if self._options.task_budget is not None:
            cmd.append(
                _flag_with_value(
                    "--task-budget", str(self._options.task_budget["total"])
                )
            )

        if self._options.model:
            cmd.append(_flag_with_value("--model", self._options.model))

        if self._options.fallback_model:
            cmd.append(
                _flag_with_value("--fallback-model", self._options.fallback_model)
            )

        if self._options.betas:
            cmd.append(_flag_with_value("--betas", ",".join(self._options.betas)))

        if self._options.permission_prompt_tool_name:
            cmd.append(
                _flag_with_value(
                    "--permission-prompt-tool",
                    self._options.permission_prompt_tool_name,
                )
            )

        if self._options.permission_mode:
            cmd.append(
                _flag_with_value("--permission-mode", self._options.permission_mode)
            )

        # With a session_store, the store decides what to continue: a session
        # it has was already rewritten to --resume before spawn. Otherwise start
        # fresh, as materialize_resume_session documents, rather than let the
        # CLI continue a local transcript the store never saw.
        if self._options.continue_conversation and self._options.session_store is None:
            cmd.append("--continue")

        # The CLI declares --resume with an optional value, so as two arguments
        # a dash-leading value would not be bound to the flag at all; the
        # --flag=value form always binds it.
        if self._options.resume:
            self._reject_windows_cmd_metacharacters("resume", self._options.resume)
            cmd.append(_flag_with_value("--resume", self._options.resume))

        if self._options.session_id:
            self._reject_windows_cmd_metacharacters(
                "session_id", self._options.session_id
            )
            cmd.append(_flag_with_value("--session-id", self._options.session_id))

        # Handle settings and sandbox: merge sandbox into settings if both are provided
        settings_value = self._build_settings_value()
        if settings_value:
            # Two arguments: Claude Code 2.0.69 and earlier ignore
            # "--settings=<value>". A value starting with "-" can only be a file
            # path, so "./" keeps the same file and stops it being read as an option.
            settings_arg = _argument_text("--settings", settings_value)
            if settings_arg.startswith("-"):
                settings_arg = "./" + settings_arg
            cmd.extend(["--settings", settings_arg])

        if self._options.add_dirs:
            for directory in self._options.add_dirs:
                cmd.append(_flag_with_value("--add-dir", directory))

        if self._options.mcp_servers:
            if isinstance(self._options.mcp_servers, dict):
                # Process all servers, stripping instance field from SDK servers
                servers_for_cli: dict[str, Any] = {}
                for name, config in self._options.mcp_servers.items():
                    if isinstance(config, dict) and config.get("type") == "sdk":
                        # For SDK servers, pass everything except the instance field
                        sdk_config: dict[str, object] = {
                            k: v for k, v in config.items() if k != "instance"
                        }
                        servers_for_cli[name] = sdk_config
                    else:
                        # For external servers, pass as-is
                        servers_for_cli[name] = config

                # Two arguments, the flag and then the JSON, as the TypeScript
                # SDK sends it. The JSON begins with "{", so the CLI cannot read
                # it as an option.
                if servers_for_cli:
                    cmd.extend(
                        [
                            "--mcp-config",
                            json.dumps({"mcpServers": servers_for_cli}),
                        ]
                    )
            else:
                # A file path or JSON string: two arguments like the dict form,
                # except a value that begins with "-" (only a path can), which
                # is attached so the CLI cannot read it as an option.
                cmd.extend(_flag_and_value("--mcp-config", self._options.mcp_servers))

        if self._options.include_partial_messages:
            cmd.append("--include-partial-messages")

        if self._options.include_hook_events:
            cmd.append("--include-hook-events")

        if self._options.strict_mcp_config:
            cmd.append("--strict-mcp-config")

        if self._options.fork_session:
            cmd.append("--fork-session")

        if self._options.resume_session_at:
            self._reject_windows_cmd_metacharacters(
                "resume_session_at", self._options.resume_session_at
            )
            cmd.append(
                _flag_with_value("--resume-session-at", self._options.resume_session_at)
            )

        # `is not None`, not truthiness: an empty string is forwarded so the
        # CLI rejects it as a malformed declaration instead of the SDK silently
        # disarming the guard the caller believes is armed.
        if self._options.resume_drops_turn is not None:
            self._reject_windows_cmd_metacharacters(
                "resume_drops_turn", self._options.resume_drops_turn
            )
            cmd.append(
                _flag_with_value("--resume-drops-turn", self._options.resume_drops_turn)
            )

        if self._options.session_store is not None:
            cmd.append("--session-mirror")

        # Agents are always sent via initialize request (matching TypeScript SDK)
        # No --agents CLI flag needed

        if effective_setting_sources is not None:
            cmd.append(
                _flag_with_value(
                    "--setting-sources", ",".join(effective_setting_sources)
                )
            )

        # Add plugin directories
        if self._options.plugins:
            for plugin in self._options.plugins:
                if plugin["type"] == "local":
                    cmd.append(_flag_with_value("--plugin-dir", plugin["path"]))
                else:
                    raise ValueError(f"Unsupported plugin type: {plugin['type']}")

        # Add extra args for future CLI flags
        for flag, value in self._options.extra_args.items():
            if flag == "settings" and self._options.sandbox is not None:
                # _build_settings_value handles it; a second --settings flag
                # would replace its value.
                continue
            if value is None:
                # Boolean flag without value
                cmd.append(f"--{flag}")
            else:
                # Two arguments unless dash-leading: extra_args may name a flag
                # declared without a value, and the CLI rejects "--flag=value"
                # for those.
                cmd.extend(_flag_and_value(f"--{flag}", value))

        # Resolve thinking config -> --thinking / --max-thinking-tokens
        # `thinking` takes precedence over the deprecated `max_thinking_tokens`
        if self._options.thinking is not None:
            t = self._options.thinking
            if t["type"] == "adaptive":
                cmd.append(_flag_with_value("--thinking", "adaptive"))
            elif t["type"] == "enabled":
                cmd.append(
                    _flag_with_value("--max-thinking-tokens", str(t["budget_tokens"]))
                )
            elif t["type"] == "disabled":
                cmd.append(_flag_with_value("--thinking", "disabled"))

            # Narrow off the Disabled variant first so mypy knows `t["display"]` is a str
            # rather than widening to `object` across the union.
            if t["type"] != "disabled" and "display" in t:
                cmd.append(_flag_with_value("--thinking-display", t["display"]))
        elif self._options.max_thinking_tokens is not None:
            cmd.append(
                _flag_with_value(
                    "--max-thinking-tokens", str(self._options.max_thinking_tokens)
                )
            )

        if self._options.effort is not None:
            cmd.append(_flag_with_value("--effort", self._options.effort))

        # Extract schema from output_format structure if provided
        # Expected: {"type": "json_schema", "schema": {...}}
        if (
            self._options.output_format is not None
            and isinstance(self._options.output_format, dict)
            and self._options.output_format.get("type") == "json_schema"
        ):
            schema = self._options.output_format.get("schema")
            if schema is not None:
                cmd.append(_flag_with_value("--json-schema", json.dumps(schema)))

        # Always use streaming mode with stdin (matching TypeScript SDK)
        # This allows agents and other large configs to be sent via initialize request
        cmd.extend(["--input-format", "stream-json"])

        # On a resume, the CLI can rerun a tool call that a hook deferred, and do
        # it before it reads initialize, which registers the hooks. This flag
        # makes it read initialize first, and it exits if that isn't the first line.
        if self._should_await_initialize():
            cmd.append("--await-initialize")

        return cmd

    async def connect(self) -> None:
        """Start subprocess."""
        if self._process:
            return

        if self._cli_path is None:
            self._cli_path = await _in_thread(self._find_cli)

        # Validate the resolved CLI before spawning it.
        self._reject_windows_batch_cli(self._cli_path)

        cmd = self._build_command()
        try:
            # Merge environment variables. CLAUDE_CODE_ENTRYPOINT defaults to
            # sdk-py regardless of inherited process env; options.env can override
            # it. CLAUDE_AGENT_SDK_VERSION is always set by the SDK.
            # Filter out CLAUDECODE so SDK-spawned subprocesses don't think
            # they're running inside a Claude Code parent (see #573).
            inherited_env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}
            process_env = {
                **inherited_env,
                "CLAUDE_CODE_ENTRYPOINT": "sdk-py",
                **self._options.env,
                "CLAUDE_AGENT_SDK_VERSION": __version__,
            }

            # A label from an outer SDK session names that session's app. Set
            # counts even when empty: that is how a developer opts out.
            process_env.pop(DERIVED_CLIENT_APP_ENV, None)
            if self._options.client_app is not None:
                process_env[EXPLICIT_CLIENT_APP_ENV] = self._options.client_app
            if EXPLICIT_CLIENT_APP_ENV not in process_env:
                derived_client_app = await self._derive_client_app()
                if derived_client_app is not None:
                    process_env[DERIVED_CLIENT_APP_ENV] = derived_client_app

            # Propagate active OTEL trace context to the CLI so its spans
            # parent under the caller's distributed trace. No-op if
            # opentelemetry-api is not installed or there's no active span.
            try:
                from opentelemetry import propagate

                carrier: dict[str, str] = {}
                propagate.inject(carrier)
                if "traceparent" in carrier:
                    # Active span present: scrub stale inherited W3C context
                    # (CI/k8s ambient env) before writing the fresh values, so
                    # an inherited TRACESTATE isn't paired with a new
                    # TRACEPARENT. Explicit ClaudeAgentOptions.env always wins.
                    # Gate on the traceparent key (not carrier truthiness) so a
                    # baggage-only / non-W3C carrier doesn't scrub a valid
                    # inherited TRACEPARENT.
                    for key in ("TRACEPARENT", "TRACESTATE"):
                        if key not in self._options.env:
                            process_env.pop(key, None)
                    for k, v in carrier.items():
                        key = k.upper()
                        if key not in self._options.env:
                            process_env[key] = v
            except Exception:  # noqa: BLE001 - best-effort tracing must never break connect()
                logger.debug("OTEL trace context injection failed", exc_info=True)

            # Query waits for the CLI's session_state_changed "idle" before
            # closing stdin on a run that serves control requests (#1190). Ask
            # for the frames it drops (sdk_host_only) unless the caller chose
            # a value, in any case; CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS stays
            # the caller's own opt-in to seeing them.
            if not any(
                key.upper() == _SDK_READS_SESSION_STATE_ENV for key in process_env
            ):
                process_env[_SDK_READS_SESSION_STATE_ENV] = "1"

            # Enable file checkpointing if requested
            if self._options.enable_file_checkpointing:
                process_env["CLAUDE_CODE_ENABLE_SDK_FILE_CHECKPOINTING"] = "true"

            if self._cwd:
                process_env["PWD"] = self._cwd

            # Pipe stderr only when the caller registered a callback.
            stderr_dest = PIPE if self._options.stderr is not None else None

            # If the loop is closed here, the CLI may start without the SDK learning its
            # pid. may_be_running() then stays True, unless asyncio is known to kill it.
            self._spawning = True
            self._grace_ends = None
            self._warned_stopping = False
            kills_on_error = _open_process_kills_on_error()
            try:
                self._process = await anyio.open_process(
                    cmd,
                    stdin=PIPE,
                    stdout=PIPE,
                    stderr=stderr_dest,
                    cwd=self._cwd,
                    env=process_env,
                    user=self._options.user,
                )
            except (Exception, GeneratorExit):
                self._spawning = not kills_on_error
                raise
            _ACTIVE_CHILDREN.add(self._process)
            if sys.platform == "linux":
                after_exit: list[Callable[[], None]] = []
                end_watch = stop_when_loop_closes(
                    self._process,
                    partial(_ACTIVE_CHILDREN.discard, self._process),
                    after_exit,
                )
                if end_watch is not None:
                    self._end_loop_watch = end_watch
                    self._after_exit = after_exit

            if self._process.stdout:
                self._stdout_stream = TextReceiveStream(self._process.stdout)

            # Setup stderr stream if piped
            if stderr_dest is PIPE and self._process.stderr:
                self._stderr_stream = TextReceiveStream(self._process.stderr)
                # Spawn the stderr reader via spawn_detached (not a manually-
                # entered TaskGroup) so cleanup has no trio task-affinity —
                # same pattern as Query._read_task.
                self._stderr_task = spawn_detached(self._handle_stderr())

            # Setup stdin for streaming (always used now)
            if self._process.stdin:
                self._stdin_stream = TextSendStream(self._process.stdin)

            self._ready = True

        except FileNotFoundError as e:
            # Check if the error comes from the working directory or the CLI
            if self._cwd and not Path(self._cwd).exists():
                error = CLIConnectionError(
                    f"Working directory does not exist: {self._cwd}"
                )
                self._exit_error = error
                raise error from e
            error = CLINotFoundError(f"Claude Code not found at: {self._cli_path}")
            self._exit_error = error
            raise error from e
        except Exception as e:
            error = CLIConnectionError(f"Failed to start Claude Code: {e}")
            self._exit_error = error
            raise error from e

    async def _handle_stderr(self) -> None:
        """Handle stderr stream - read and invoke callbacks."""
        if not self._stderr_stream:
            return

        def emit(line: str) -> None:
            line = line.rstrip()
            if not line:
                return

            # Call the stderr callback if provided. Isolate per-line so a
            # raise in the user's callback doesn't terminate the loop and
            # silently drop every subsequent line for the rest of the
            # session.
            if self._options.stderr:
                try:
                    self._options.stderr(line)
                except Exception:
                    logger.debug("stderr callback raised; continuing", exc_info=True)

        # `options.stderr` is documented to receive lines, but the stream yields
        # chunks, so frame the lines here rather than handing the callback
        # whatever a read happened to return.
        framer = _LineFramer()
        try:
            async for chunk in self._stderr_stream:
                for line in framer.push(chunk):
                    emit(line)
                # A producer that never emits a newline can't grow the buffer
                # without bound; flush it as a partial line instead.
                if framer.pending_len > self._max_buffer_size:
                    emit(framer.flush())
        except anyio.ClosedResourceError:
            pass  # Stream closed, exit normally
        except Exception:
            logger.debug("stderr stream read failed", exc_info=True)
        finally:
            # In a `finally` so the last partial line still reaches the callback
            # when close() cancels this task: cancellation arrives as a
            # BaseException, which neither `except` above catches. A diagnostic
            # written without a trailing newline before the CLI stalled is
            # exactly what the caller needs at that moment. `emit` is
            # synchronous, so it is safe to run during cancellation unwind.
            emit(framer.flush())

    def may_be_running(self) -> bool:
        """False only if the CLI is known not to be running. Needs no event loop.

        Where the event loop is closed, asyncio no longer learns that the CLI exited,
        so this asks the operating system (not on Windows).
        """
        if self._process is None:
            return self._spawning
        if self._process.returncode is not None:
            return False
        return not _known_to_have_exited(self._process.pid)

    def call_after_exit_if_loop_closes(self, call: Callable[[], None]) -> bool:
        """Call `call` once the CLI has exited, if its event loop is closed first.

        Returns whether that will happen: only where connect() watches the loop (Linux,
        on asyncio), and only if the CLI is still running and the transport isn't closed.
        """
        if self._after_exit is None or not self._process:
            return False
        if self._process.returncode is not None:
            return False
        self._after_exit.append(call)
        return True

    async def close(self) -> None:
        """Close the transport, and stop the CLI even if the close is cancelled.

        The CLI gets 5 seconds to finish after its input ends (see `_close()`). A
        raw asyncio cancellation, such as `task.cancel()` or `asyncio.wait_for()`
        firing, ends `_close()` early. Then the CLI gets the rest of its 5 seconds
        here, and is stopped if need be, before the cancellation is raised.
        """
        process = self._process
        try:
            await self._close()
        except asyncio.CancelledError:
            if process is not None:
                await self._stop(process)
            raise
        finally:
            if process is not None and process.returncode is not None:
                self._end_loop_watch()

    async def _stop(self, process: Process) -> None:
        """Finish a close that was cancelled.

        The CLI gets the rest of its 5 seconds, so that it can write the last message
        to its session file (see #625). If it still runs then, it gets SIGTERM, and
        SIGKILL 5 seconds later. More cancellations don't cut that short.
        """
        self._ready = False
        if self._stdin_stream:  # The cancellation came before `_close()` closed it.
            with suppress(Exception, asyncio.CancelledError):
                await self._stdin_stream.aclose()
            self._stdin_stream = None
        deadline = self._grace_ends
        if deadline is None:
            deadline = anyio.current_time() + _EXIT_GRACE_SECONDS
        await self._wait_for_exit(process, deadline)
        if process.returncode is None:
            self._warn_stopping(process)
        for send_signal in (process.terminate, process.kill):
            if process.returncode is not None:
                break
            with suppress(ProcessLookupError):
                send_signal()
            await self._wait_for_exit(process, anyio.current_time() + 5)
        if process.returncode is not None:
            _ACTIVE_CHILDREN.discard(process)

    async def _wait_for_exit(self, process: Process, deadline: float) -> None:
        """Wait until the CLI exits or `deadline`, whatever is cancelled meanwhile."""
        while process.returncode is None and anyio.current_time() < deadline:
            with (
                suppress(asyncio.CancelledError),
                anyio.move_on_after(deadline - anyio.current_time(), shield=True),
            ):
                await process.wait()

    def _warn_stopping(self, process: Process) -> None:
        """Log, once, that the CLI is being stopped, since nothing else reports it."""
        if self._warned_stopping:
            return
        self._warned_stopping = True
        logger.warning(
            "Claude Code (pid %s) was still running %s seconds "
            "after its input was closed, so the SDK stopped "
            "it. Any unfinished work was lost, such as a reply "
            "in progress, a sub-agent or a background shell "
            "command. To let background sub-agents finish, "
            "read query() to the end, or set "
            "ClaudeAgentOptions(wait_for_background_agents="
            "True) and read ClaudeSDKClient.receive_response() "
            "to the end before disconnecting.",
            process.pid,
            _EXIT_GRACE_SECONDS,
        )

    async def _close(self) -> None:
        """Close the transport and clean up resources.

        The whole body runs inside a shielded cancel scope. Cleanup is
        routinely reached while the caller's task is being cancelled (e.g.
        `async with ClaudeSDKClient()` unwinding on cancel), and an
        unshielded close() would abort at the first await — before the
        terminate/kill escalation ran — orphaning the CLI child, which then
        surfaces as `<defunct>` once nothing is left to wait() on it.

        Every await in *this* scope is bounded (~20s worst case), so an anyio
        cancellation is delayed but never blocked: the stream `aclose()`s are a
        non-blocking `close()` plus a checkpoint on both anyio backends (they
        never await `wait_closed()`, so undrained stdin cannot wedge them), the
        stderr task is cancelled before it is awaited, and the lock acquire and
        every process `wait()` carry an explicit deadline.

        Caveat: an anyio shield only defers cancellation that *originates from
        an anyio cancel scope*. A raw asyncio cancellation (`asyncio.wait_for` /
        `asyncio.timeout` firing, a bare `task.cancel()`, loop shutdown) is
        still delivered at the next await in here and skips the rest. `close()`
        then waits for the CLI, and stops it if need be.
        """
        if not self._process:
            self._ready = False
            return

        with anyio.CancelScope(shield=True):
            # Cancel stderr reader if active
            if self._stderr_task is not None and not self._stderr_task.done():
                self._stderr_task.cancel()
                with suppress(Exception):
                    await self._stderr_task.wait()
            self._stderr_task = None

            # Close stdin stream (hold the write lock to prevent a race with
            # concurrent writes). Bounded: a writer blocked on a full stdin
            # pipe must not pin the shielded scope forever.
            lock_held = False
            with anyio.move_on_after(5):
                await self._write_lock.acquire()
                lock_held = True
            try:
                self._ready = False  # Set inside lock to prevent TOCTOU with write()
                if self._stdin_stream:
                    with suppress(Exception):
                        await self._stdin_stream.aclose()
                    self._stdin_stream = None
            finally:
                if lock_held:
                    self._write_lock.release()

            if self._stderr_stream:
                with suppress(Exception):
                    await self._stderr_stream.aclose()
                self._stderr_stream = None

            # Wait for graceful shutdown after stdin EOF, then terminate if
            # needed. The subprocess needs time to flush its session file after
            # receiving EOF on stdin. Without this grace period, SIGTERM can
            # interrupt the write and cause the last assistant message to be
            # lost (see #625).
            try:
                if self._process.returncode is None:
                    if self._grace_ends is None:
                        self._grace_ends = anyio.current_time() + _EXIT_GRACE_SECONDS
                    try:
                        with anyio.fail_after(_EXIT_GRACE_SECONDS):
                            await self._process.wait()
                    except TimeoutError:
                        # Graceful shutdown timed out — force terminate, and
                        # say so. Not if it has already exited: wait() can also
                        # time out on a pipe that a child process still holds
                        # open.
                        if self._process.returncode is None:
                            self._warn_stopping(self._process)
                        with suppress(ProcessLookupError):
                            self._process.terminate()
                        try:
                            with anyio.fail_after(5):
                                await self._process.wait()
                        except TimeoutError:
                            # SIGTERM handler blocked — force kill (SIGKILL)
                            with suppress(ProcessLookupError):
                                self._process.kill()
                            with suppress(Exception), anyio.fail_after(5):
                                await self._process.wait()
            finally:
                # Only stop tracking a child we actually reaped. A still-running
                # process (kill raced, or wait timed out) stays in the set so the
                # atexit reaper gets a chance at it — dropping it here is what
                # turned a cancelled close() into a leaked child. The reaper only
                # sends SIGTERM, so this rescues a child that is on its way out,
                # not one that survived SIGKILL.
                if self._process.returncode is not None:
                    _ACTIVE_CHILDREN.discard(self._process)

            self._process = None
            self._stdout_stream = None
            self._stdin_stream = None
            self._stderr_stream = None
            self._exit_error = None

    async def write(self, data: str) -> None:
        """Write raw data to the transport."""
        async with self._write_lock:
            # All checks inside lock to prevent TOCTOU races with close()/end_input()
            if not self._ready or not self._stdin_stream:
                raise CLIConnectionError("ProcessTransport is not ready for writing")

            if self._process and self._process.returncode is not None:
                raise CLIConnectionError(
                    f"Cannot write to terminated process (exit code: {self._process.returncode})"
                )

            if self._exit_error:
                raise CLIConnectionError(
                    f"Cannot write to process that exited with error: {self._exit_error}"
                ) from self._exit_error

            try:
                await self._stdin_stream.send(data)
            except Exception as e:
                self._ready = False
                self._exit_error = CLIConnectionError(
                    f"Failed to write to process stdin: {e}"
                )
                raise self._exit_error from e

    async def end_input(self) -> None:
        """End the input stream (close stdin)."""
        async with self._write_lock:
            if self._stdin_stream:
                with suppress(Exception):
                    await self._stdin_stream.aclose()
                self._stdin_stream = None

    def read_messages(self) -> AsyncIterator[dict[str, Any]]:
        """Read and parse messages from the transport."""
        return self._read_messages_impl()

    async def _read_messages_impl(self) -> AsyncIterator[dict[str, Any]]:
        """Internal implementation of read_messages."""
        if not self._process or not self._stdout_stream:
            raise CLIConnectionError("Not connected")

        # The CLI writes NDJSON: one message per line. Frame the lines out of
        # the chunks the stream actually yields (see _LineFramer).
        framer = _LineFramer()

        def guard(length: int) -> None:
            """Bound a single message, whether it is complete yet or not."""
            if length > self._max_buffer_size:
                raise SDKJSONDecodeError(
                    f"JSON message exceeded maximum buffer size of {self._max_buffer_size} bytes",
                    ValueError(
                        f"Buffer size {length} exceeds limit {self._max_buffer_size}"
                    ),
                )

        try:
            async for chunk in self._stdout_stream:
                for line in framer.push(chunk):
                    guard(len(line))
                    data = _parse_stdout_line(line)
                    if data is not None:
                        self._check_claude_version(data)
                        yield data
                guard(framer.pending_len)

        except anyio.ClosedResourceError:
            pass
        except GeneratorExit:
            # Client disconnected: return without falling through to the
            # process-exit check, since awaiting there would make CPython
            # complain that the async generator ignored GeneratorExit.
            return

        # Flush whatever is left. The CLI terminates every message with "\n", so
        # a residual tail means either a producer that omits the final newline
        # (yield it) or one cut off mid-write (unrecoverable — drop it).
        tail = framer.flush()
        try:
            data = _parse_stdout_line(tail)
        except SDKJSONDecodeError:
            logger.debug("Dropping truncated JSON at end of CLI stdout: %s", tail[:200])
            data = None
        if data is not None:
            yield data

        # Check process completion and handle errors
        try:
            returncode = await self._process.wait()
            if not self._after_exit:
                # Otherwise the watch still has work to do if the loop is closed.
                self._end_loop_watch()
        except Exception:
            returncode = -1

        # Use exit code for error detection
        if returncode is not None and returncode != 0:
            self._exit_error = ProcessError(
                f"Command failed with exit code {returncode}",
                exit_code=returncode,
                stderr="Check stderr output for details",
            )
            raise self._exit_error

    async def _derive_client_app(self) -> str | None:
        """Name the app for a CLI that keeps the label from what it spawns.

        Nothing runs the CLI before connect() spawns it, so only the bundled
        CLI's version is known here, from the file recorded beside it. Any other
        CLI counts as too old, and so does a bundled one with no such file. The
        pin is only a shortcut: below the minimum, nothing reads the disk.
        """
        try:
            if not self._meets_derived_client_app_minimum(__cli_version__):
                return None
            return await _in_thread(self._derive_for_bundled_cli)
        except Exception:  # noqa: BLE001 - a label must never break connect()
            logger.debug("Could not derive an app label", exc_info=True)
            return None

    def _derive_for_bundled_cli(self) -> str | None:
        """Name the app if this is the bundled CLI and its record qualifies."""
        if self._cli_path is None or self._cli_path != self._find_bundled_cli():
            return None
        version_file = Path(self._cli_path).with_name(_BUNDLED_CLI_VERSION_FILE)
        if not self._meets_derived_client_app_minimum(version_file.read_text()):
            return None
        return derive_client_app()

    @staticmethod
    def _meets_derived_client_app_minimum(version: str) -> bool:
        minimum = DERIVED_CLIENT_APP_MINIMUM_CLAUDE_CODE_VERSION
        match = re.match(r"(\d{1,9})\.(\d{1,9})\.(\d{1,9})", version)
        return match is not None and (
            [int(x) for x in match.groups()] >= [int(x) for x in minimum.split(".")]
        )

    def _check_claude_version(self, data: dict[str, Any]) -> None:
        """Warn if the CLI's first init message shows it is an old version.

        The version comes from the running CLI rather than from a separate
        ``cli_path -v``, so ``cli_path`` is only ever executed by connect().
        """
        if self._version_checked or (data.get("type"), data.get("subtype")) != (
            "system",
            "init",
        ):
            return
        self._version_checked = True
        # Versions below the minimum, and the first 2.0 releases, don't send one.
        version = data.get("claude_code_version")
        match = re.match(r"(\d{1,9})\.(\d{1,9})\.(\d{1,9})", str(version))
        if not match:
            logger.warning(
                "Claude Code at %s is too old to report its version, and may be "
                "unsupported in the Agent SDK. Minimum required version is %s. "
                "Some features may not work correctly.",
                self._cli_path,
                MINIMUM_CLAUDE_CODE_VERSION,
            )
        minimum = VERBATIM_PROMPTS_MINIMUM_CLAUDE_CODE_VERSION
        if self._options.verbatim_prompts and (
            not match
            or [int(x) for x in match.groups()] < [int(x) for x in minimum.split(".")]
        ):
            logger.warning(
                "verbatim_prompts is enabled, but Claude Code "
                "version %s at %s ignores it: prompts will still "
                "have @path mentions expanded and slash commands "
                "dispatched. Claude Code %s or later is required.",
                version or "unknown",
                self._cli_path,
                minimum,
            )

    def _should_await_initialize(self) -> bool:
        """Whether to pass --await-initialize: on a resume with the bundled CLI.

        The resume can also be set through extra_args. Other CLIs may be too old
        for the flag and would exit on it. It's also left off when extra_args sets
        sdk-url, because the CLI refuses the two together.
        """
        # A key can hold its value too, as in `sdk-url=<url>`.
        extra_flags = {key.partition("=")[0] for key in self._options.extra_args}
        resumes = (
            self._options.resume
            or self._options.continue_conversation
            or extra_flags & {"resume", "continue", "from-pr"}
        )
        if not resumes or "sdk-url" in extra_flags:
            return False
        return self._cli_path == self._find_bundled_cli()

    def is_ready(self) -> bool:
        """Check if transport is ready for communication."""
        return self._ready
