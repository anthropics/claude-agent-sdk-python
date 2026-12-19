"""One model reply for a host application that runs its own agent loop.

:func:`single_inference` is for a host that owns the conversation, the tools
and the loop, and wants Claude Code to do one thing:
send the host's conversation to the model once and hand back what the model
said. It is the counterpart of importing a conversation into a disposable
session and asking for one tool turn.

How one call works:

1. The conversation is written to a private in-memory
   :class:`~claude_agent_sdk.types.SessionStore`
   (:func:`conversation_to_session_entries`) and resumed through the SDK's
   ordinary store-backed resume, so credentials and the temporary config
   directory are handled by the same code as any other resume.
2. ``CLAUDE_CODE_RESUME_INTERRUPTED_TURN=1`` makes Claude Code continue the
   imported conversation without a prompt on stdin, so nothing is added to it.
3. The host's tools are offered as declarations only. A ``PreToolUse`` hook
   and ``can_use_tool`` both deny every call, and ``max_turns=1`` ends the run
   after the first reply, so the model's tool calls come back to the host
   unexecuted.
4. The reply is checked before it is returned: exactly one model request was
   observed, no tool ran inside Claude Code, and the tool calls seen on the
   raw stream match the ones Claude Code parsed. Anything else raises
   :class:`InferenceBoundaryError`; a host must not act on such a reply.
5. A reply that ends for a reason other than ``end_turn`` or ``tool_use``
   (``max_tokens``, ``refusal``) makes Claude Code ask the model to continue,
   which no documented setting turns off. The CLI is therefore stopped as soon
   as such a stop reason is seen on the stream, and the reply is returned as
   ``cut_short``. That is a race this module has so far always won in tests,
   not a guarantee of the runtime.

Requests Claude Code makes outside its main loop do not appear on the stream.
The one found so far, summarizing an over-long conversation, is turned off
(``DISABLE_AUTO_COMPACT``, ``DISABLE_COMPACT``) and treated as a boundary error
if it is announced anyway. A count of requests that can be trusted without
reservation comes only from the API side, as in the contract tests.

What Claude Code still adds to the request is outside this module's control
(its identity line in the system prompt, environment reminders next to the
last user message unless ``--bare`` is used, its own sampling parameters). The
behavior steps 2 and 5 rely on is observed on Claude Code 2.1.353 rather than
documented; ``tests/test_single_inference_runtime.py`` pins it against a real
CLI.

Two ways to hand the conversation over
--------------------------------------

Step 1 above is the default. Store-backed resume builds a temporary
configuration directory for Claude Code and copies the credentials there, and
when the environment names no key or token it reads Claude Code's stored
sign-in for that (on macOS, from the Keychain). A host that must leave a
sign-in entirely to Claude Code passes ``session_on_disk=True`` instead: the
conversation is written as a session file under Claude Code's own projects
directory, resumed from there, and removed when the call ends. This SDK then
reads and copies no credential; Claude Code runs in its own configuration
directory and finds its sign-in the way it always does.

``--bare`` reads no sign-in at all, so that route runs without it, and Claude
Code then tells the model about its surroundings in reminders of its own (see
:data:`~claude_agent_sdk._internal.conversation_import.ANNOUNCEMENT_TYPES`). It
says them once per session, and every call here is a new session, so they
would move to the newest message on each call and no two requests would share
a prefix the prompt cache could reuse. ``announcements`` carries them from one
call to the next to keep them where they were first said.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import anyio

from .._errors import ClaudeSDKError
from ..types import (
    AssistantMessage,
    ClaudeAgentOptions,
    HookContext,
    HookInput,
    HookJSONOutput,
    HookMatcher,
    PermissionResultDeny,
    RateLimitEvent,
    ResultMessage,
    SessionKey,
    StreamEvent,
    SystemMessage,
    ToolUseBlock,
)
from .conversation_import import (
    announcement_rows,
    conversation_digest,
    conversation_to_session_entries,
    ends_with_tool_results_only,
    splice_announcements,
)
from .session_store import InMemorySessionStore
from .sessions import _entries_to_jsonl, _get_projects_dir, project_key_for_directory
from .transport import Transport

__all__ = [
    "BOUNDARY_ENV",
    "CONTINUATION_TEXT",
    "DEFAULT_ENV",
    "HostTool",
    "InferenceBoundaryError",
    "SingleInference",
    "SingleInferenceError",
    "single_inference",
]

_DENIED = "The host application runs tools; this runtime never does."

CONTINUATION_TEXT = "Continue from where you left off."
"""The line Claude Code puts after trailing tool results unless told another."""

BOUNDARY_ENV: dict[str, str] = {
    # Continue the imported conversation without a stdin prompt.
    "CLAUDE_CODE_RESUME_INTERRUPTED_TURN": "1",
    # The host decides which tools exist; no deferred tool loading.
    "ENABLE_TOOL_SEARCH": "false",
    # The host owns instructions and compaction.
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
    # And what the model is told as the conversation goes on: no notes about
    # tasks, changed files or skills, and no token budget, which is restated
    # next to the newest message on every call.
    "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1",
    # Left on, Claude Code answers an over-long prompt by summarizing the
    # conversation in requests of its own and sending the summary instead.
    "DISABLE_AUTO_COMPACT": "1",
    "DISABLE_COMPACT": "1",
    # A stream that breaks is an error for the host to see, not a reason for a
    # second, unobserved request.
    "CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK": "1",
    # Through a gateway, a 400 is otherwise retried without the earlier turns'
    # thinking blocks: a different conversation from the one the host sent.
    "CLAUDE_CODE_DISABLE_REPLAYED_THINKING_PROBE": "1",
}
"""Environment :func:`single_inference` always sets; a caller cannot override it."""

DEFAULT_ENV: dict[str, str] = {
    # One call is one attempt, so the host's own retry policy is the only one.
    "CLAUDE_CODE_MAX_RETRIES": "0",
}
"""Environment :func:`single_inference` sets unless ``options.env`` says otherwise."""

# Stop reasons after which the reply is whole. After any other one (max_tokens,
# refusal, ...) Claude Code would ask the model to carry on, which is a second
# request the host did not ask for.
_COMPLETE = ("end_turn", "tool_use", "stop_sequence")

# Options that would let Claude Code act on its own, or that this call sets.
_REFUSED = (
    "can_use_tool",
    "hooks",
    "mcp_servers",
    "agents",
    "plugins",
    "allowed_tools",
    "resume",
    "continue_conversation",
    "session_store",
    "session_id",
    "fork_session",
    "resume_session_at",
    "resume_drops_turn",
    "enable_file_checkpointing",
    "output_format",
    "tool_aliases",
)


class SingleInferenceError(ClaudeSDKError):
    """The model request failed, or Claude Code did not produce a reply."""

    def __init__(self, message: str, *, status: int | None = None):
        super().__init__(message)
        self.status = status


class InferenceBoundaryError(SingleInferenceError):
    """Claude Code did something other than one model request and no tool run.

    The reply, if any, is discarded: the host cannot know which request the
    blocks belong to or whether a tool already ran.
    """


@dataclass(frozen=True)
class HostTool:
    """A tool the host application executes; Claude Code only declares it."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class SingleInference:
    """What the model said in one request."""

    content: list[dict[str, Any]]
    """The reply's content blocks as the API streamed them (text, thinking with
    its signature, ``tool_use``), with host tool names restored."""
    tool_calls: list[dict[str, Any]]
    """The ``tool_use`` blocks of ``content``: ``{"id", "name", "input"}``. None
    of them has run. A name that is not one of the host's tools is returned as
    the model wrote it, for the host to reject."""
    stop_reason: str | None
    """The API's stop reason for the reply (``end_turn``, ``tool_use``, ...)."""
    usage: dict[str, Any]
    """Token usage the API reported for the request."""
    model: str | None
    total_cost_usd: float | None
    result_subtype: str
    """How the run ended: ``success``; ``error_max_turns`` when the reply asked
    for tools (Claude Code's turn limit stopped it before a second request); or
    ``cut_short`` when the reply ended for another reason (``max_tokens``,
    ``refusal``) and this SDK stopped Claude Code before it could ask the model
    to continue. A ``cut_short`` reply carries no tool calls and no cost."""
    session_id: str
    message_id: str | None = None
    appended_text: str | None = None
    """Text Claude Code put after the conversation's last tool results, which the
    model saw and the host did not write. ``None`` when the conversation ended
    with text of its own, in which case nothing was added."""
    result: ResultMessage | None = field(default=None, repr=False)
    init: dict[str, Any] = field(default_factory=dict, repr=False)
    """What Claude Code reported about the session when it started it:
    ``apiKeySource`` (``"none"`` when no API key signs the requests), ``tools``,
    ``mcp_servers``, ``claude_code_version`` and the rest of its ``init``
    message."""
    rate_limits: list[dict[str, Any]] = field(default_factory=list)
    """The plan limit states Claude Code reported during the call, as it sent
    them (``status``, ``rateLimitType``, ``resetsAt``, ``overageStatus``,
    ``isUsingOverage``, ...). Empty when the credential has no plan limits."""
    announcements: list[dict[str, Any]] | None = field(default=None, repr=False)
    """What to pass as ``announcements`` on the next call of this conversation;
    ``None`` when the call was not given any. The rows hold what Claude Code told
    the model about its surroundings, which with a sign-in includes the
    account's email address: keep them in memory, out of logs and transcripts."""


def _options(
    base: ClaudeAgentOptions,
    tools: Sequence[HostTool],
    server_name: str,
    store: InMemorySessionStore | None,
    session_id: str,
    cwd: str,
    executed: list[str],
    continuation_text: str = "",
    *,
    prefixed: bool = True,
    persist: bool = False,
) -> ClaudeAgentOptions:
    # Imported here: claude_agent_sdk/__init__ defines these and imports this package.
    from .. import SdkMcpTool, create_sdk_mcp_server

    defaults = ClaudeAgentOptions()
    for name in _REFUSED:
        if getattr(base, name) != getattr(defaults, name):
            raise ValueError(
                f"single_inference() sets or forbids ClaudeAgentOptions.{name}"
            )
    if base.tools:
        raise ValueError(
            "single_inference() offers only the host's tools; leave tools empty"
        )
    if base.max_turns not in (None, 1):
        raise ValueError("single_inference() is one turn; leave max_turns unset")
    if base.permission_mode not in (None, "default"):
        raise ValueError(
            "single_inference() denies every tool; leave permission_mode unset"
        )

    def declared(tool: HostTool) -> SdkMcpTool[Any]:
        async def never(_args: Any) -> dict[str, Any]:
            executed.append(tool.name)
            return {"content": [{"type": "text", "text": _DENIED}], "is_error": True}

        return SdkMcpTool(tool.name, tool.description, tool.input_schema, never)

    async def deny_hook(
        _input: HookInput, _tool_use_id: str | None, _context: HookContext
    ) -> HookJSONOutput:
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": _DENIED,
            }
        }

    async def deny_permission(
        _name: str, _input: dict[str, Any], _context: Any
    ) -> PermissionResultDeny:
        return PermissionResultDeny(message=_DENIED, interrupt=False)

    return replace(
        base,
        cwd=cwd,
        tools=[],
        skills=[],
        setting_sources=[],
        strict_mcp_config=True,
        mcp_servers={
            server_name: create_sdk_mcp_server(
                name=server_name, tools=[declared(t) for t in tools]
            )
        }
        if tools
        else {},
        permission_mode="default",
        can_use_tool=deny_permission,
        # A hook that fails must block the call, not let it through.
        hooks={"PreToolUse": [HookMatcher(hooks=[deny_hook], on_failure="block")]},
        max_turns=1,
        include_partial_messages=True,
        session_store=store,
        resume=session_id,
        env={
            **DEFAULT_ENV,
            **base.env,
            **BOUNDARY_ENV,
            # The names in the conversation and the names on offer must agree.
            "CLAUDE_AGENT_SDK_MCP_NO_PREFIX": "0" if prefixed else "1",
            "CLAUDE_CODE_RESUME_PROMPT": continuation_text or CONTINUATION_TEXT,
        },
        # The session is disposable: nothing is written back, unless the caller
        # wants to read what Claude Code added to it.
        extra_args={
            **base.extra_args,
            **({} if persist else {"no-session-persistence": None}),
        },
    )


def _write_session(
    env: Mapping[str, str], cwd: str, session_id: str, entries: Sequence[Any]
) -> tuple[Path, bool]:
    """Write a session where the resuming Claude Code looks for it.

    Returns the file and whether its folder had to be made.
    """
    folder = _get_projects_dir(dict(env)) / project_key_for_directory(cwd)
    made = not folder.exists()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / f"{session_id}.jsonl"
    # A new file only the person can read: the conversation is theirs.
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        file.write(_entries_to_jsonl(list(entries)))
    return path, made


def _session_rows(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        # A CLI that was stopped can leave half a line behind.
        with contextlib.suppress(ValueError):
            row = json.loads(line)
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _remove_session(path: Path, made_folder: bool) -> None:
    with contextlib.suppress(OSError):
        path.unlink()
    if made_folder:
        # Only when empty: anything else in it is not this call's.
        with contextlib.suppress(OSError):
            path.parent.rmdir()


class _Reply:
    """Assemble one streamed reply and count how many replies were started."""

    def __init__(self) -> None:
        self.starts = 0
        self.message_id: str | None = None
        self.model: str | None = None
        self.usage: dict[str, Any] = {}
        self.stop_reason: str | None = None
        self.blocks: dict[int, dict[str, Any]] = {}
        self.partial_json: dict[int, str] = {}
        self.broken: set[int] = set()
        self.parsed_calls: list[tuple[str, str]] = []

    def stream(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "message_start":
            self.starts += 1
            message = event.get("message") or {}
            self.message_id, self.model = message.get("id"), message.get("model")
            self.usage = dict(message.get("usage") or {})
            self.blocks, self.partial_json, self.stop_reason = {}, {}, None
            self.broken = set()
        elif kind == "content_block_start":
            self.blocks[event["index"]] = copy.deepcopy(
                event.get("content_block") or {}
            )
        elif kind == "content_block_delta":
            block, delta = self.blocks.get(event["index"]), event.get("delta") or {}
            if block is None:
                raise InferenceBoundaryError(
                    "the stream sent a delta for a block it never started"
                )
            if delta.get("type") == "text_delta":
                block["text"] = block.get("text", "") + delta.get("text", "")
            elif delta.get("type") == "thinking_delta":
                block["thinking"] = block.get("thinking", "") + delta.get(
                    "thinking", ""
                )
            elif delta.get("type") == "signature_delta":
                block["signature"] = block.get("signature", "") + delta.get(
                    "signature", ""
                )
            elif delta.get("type") == "input_json_delta":
                index = event["index"]
                self.partial_json[index] = self.partial_json.get(index, "") + delta.get(
                    "partial_json", ""
                )
            elif delta.get("type") == "citations_delta":
                block.setdefault("citations", []).append(delta.get("citation"))
        elif kind == "content_block_stop":
            index = event["index"]
            if index in self.partial_json:
                # A reply cut off by the output limit can end inside a call's
                # arguments; whether that is an error depends on the stop reason.
                try:
                    parsed = json.loads(self.partial_json.pop(index) or "{}")
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, dict):
                    self.blocks[index]["input"] = parsed
                else:
                    self.broken.add(index)
        elif kind == "message_delta":
            self.stop_reason = (event.get("delta") or {}).get(
                "stop_reason", self.stop_reason
            )
            self.usage.update(event.get("usage") or {})

    def content(self) -> list[dict[str, Any]]:
        return [self.blocks[i] for i in sorted(self.blocks) if i not in self.broken]


def _stop_now(client: Any) -> None:
    """Kill the CLI at once: an abandoned call must not keep a request running."""
    process = getattr(getattr(client, "_transport", None), "_process", None)
    if process is not None and process.returncode is None:
        with contextlib.suppress(ProcessLookupError, OSError):
            process.kill()


async def single_inference(
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[HostTool] = (),
    options: ClaudeAgentOptions | None = None,
    server_name: str = "host",
    on_stream_event: Callable[[dict[str, Any]], None] | None = None,
    continuation_text: str = CONTINUATION_TEXT,
    start_timeout: float | None = 300.0,
    transport: Transport | None = None,
    prefix_tool_names: bool = True,
    session_on_disk: bool = False,
    announcements: Sequence[Mapping[str, Any]] | None = None,
) -> SingleInference:
    """Send ``messages`` to the model once and return its reply, running nothing.

    Args:
        messages: The whole conversation in Messages API form, ending with the
            user message the model should answer (a prompt, or the tool results
            of its last calls). A ``tool_use`` whose name is one of ``tools``
            is shown to the model under the name Claude Code gives that tool.
        tools: The tools the model may ask for. They are declared, never run.
        options: Model, system prompt, CLI path, working directory, thinking
            and environment for the call. Options that would let Claude Code
            use tools, sessions or settings of its own are refused.
        server_name: Name of the in-process MCP server that carries the
            declarations; tools reach the model as ``mcp__<server_name>__<name>``
            unless ``prefix_tool_names`` is off.
        on_stream_event: Called with each raw API stream event of the reply.
        continuation_text: When the conversation ends with tool results and no
            text after them, Claude Code adds a line of text there, and it
            cannot be empty. This is that line; the reply's ``appended_text``
            says when it was used. End the conversation with text of the
            host's own to have nothing added.
        start_timeout: Seconds to wait for the reply to start before giving up
            (a Claude Code version that does not continue an imported
            conversation would otherwise wait forever). ``None`` waits forever.
        transport: A custom transport, for tests.
        prefix_tool_names: ``False`` offers the tools under the host's own
            names (``CLAUDE_AGENT_SDK_MCP_NO_PREFIX``), so the model reads the
            same names in the tool list and the conversation as the host wrote.
        session_on_disk: Hand the conversation over as a session file in Claude
            Code's own projects directory (``CLAUDE_CONFIG_DIR`` from
            ``options.env`` or the environment, else ``~/.claude``) and not
            through a session store. The file exists for the length of the
            call. This SDK then reads and copies no credential: use it when
            Claude Code is to answer with its own sign-in.
        announcements: The ``announcements`` of the previous call's reply for
            this conversation, or ``()`` on its first call; ``None`` (the
            default) does not use them. Needs ``session_on_disk``. See the
            module documentation. With them the session file is one Claude
            Code writes to, which is how its additions are read back.

    Raises:
        ValueError: The conversation or the options are not usable.
        SingleInferenceError: The request failed or no reply came.
        InferenceBoundaryError: More than one model request was started, a tool
            ran inside Claude Code, or the tool calls are ambiguous.
    """
    from ..client import ClaudeSDKClient

    base = options or ClaudeAgentOptions()
    prefix = f"mcp__{server_name}__" if prefix_tool_names else ""
    if announcements is not None and not session_on_disk:
        raise ValueError(
            "announcements are read back from the session file: set session_on_disk"
        )
    names = [t.name for t in tools]
    if len(set(names)) != len(names):
        raise ValueError("tool names must be unique")
    if not continuation_text.strip():
        raise ValueError("continuation_text cannot be empty")
    offered = set(names)

    def outgoing(message: Mapping[str, Any]) -> dict[str, Any]:
        content = message.get("content")
        if (
            message.get("role") != "assistant"
            or isinstance(content, str)
            or content is None
        ):
            return dict(message)
        blocks = [
            {**b, "name": prefix + b["name"]}
            if isinstance(b, Mapping)
            and b.get("type") == "tool_use"
            and b.get("name") in offered
            else b
            for b in content
        ]
        return {**message, "content": blocks}

    session_id = str(uuid.uuid4())
    cwd = os.path.realpath(str(base.cwd) if base.cwd is not None else ".")
    sent = [outgoing(m) for m in messages]
    entries = conversation_to_session_entries(
        sent,
        session_id=session_id,
        cwd=cwd,
        model=base.model or "claude",
    )
    told: list[dict[str, Any]] | None = None
    if announcements is not None:
        entries, told = splice_announcements(
            entries, sent, announcements, session_id=session_id
        )
    store: InMemorySessionStore | None = None
    if not session_on_disk:
        store = InMemorySessionStore()
        key: SessionKey = {
            "project_key": project_key_for_directory(cwd),
            "session_id": session_id,
        }
        await store.append(key, entries)
    appended = continuation_text if ends_with_tool_results_only(messages) else None

    executed: list[str] = []
    reply = _Reply()
    result: ResultMessage | None = None
    api_error: str | None = None
    cut_short = False
    init: dict[str, Any] = {}
    rate_limits: list[dict[str, Any]] = []
    call_options = _options(
        base,
        tools,
        server_name,
        store,
        session_id,
        cwd,
        executed,
        continuation_text,
        prefixed=prefix_tool_names,
        persist=told is not None,
    )
    session_file: Path | None = None
    made_folder = False
    try:
        if session_on_disk:
            session_file, made_folder = _write_session(
                call_options.env, cwd, session_id, entries
            )
        client = ClaudeSDKClient(options=call_options, transport=transport)
        async with client:
            cut_short, result, api_error = await _receive(
                client, reply, init, rate_limits, on_stream_event, start_timeout
            )
        if told is not None and session_file is not None:
            written = {entry.get("uuid") for entry in entries}
            new = [
                row
                for row in announcement_rows(_session_rows(session_file))
                if row["uuid"] not in written
            ]
            if new:
                told.append(
                    {
                        "after": len(sent),
                        "digest": conversation_digest(sent),
                        "rows": new,
                    }
                )
    finally:
        if session_file is not None:
            _remove_session(session_file, made_folder)
    extra: dict[str, Any] = {
        "init": init,
        "rate_limits": rate_limits,
        "announcements": told,
    }
    return _checked(
        reply,
        result,
        api_error,
        cut_short,
        executed,
        prefix,
        offered,
        session_id,
        appended,
        extra,
    )


async def _receive(
    client: Any,
    reply: _Reply,
    init: dict[str, Any],
    rate_limits: list[dict[str, Any]],
    on_stream_event: Callable[[dict[str, Any]], None] | None,
    start_timeout: float | None,
) -> tuple[bool, ResultMessage | None, str | None]:
    """Read one run of the CLI; return whether it was cut short, its result and any API error."""
    result: ResultMessage | None = None
    api_error: str | None = None
    cut_short = False
    try:
        stream = client.receive_response().__aiter__()
        while True:
            try:
                if reply.starts == 0 and result is None and start_timeout is not None:
                    with anyio.fail_after(start_timeout):
                        message = await stream.__anext__()
                else:
                    message = await stream.__anext__()
            except StopAsyncIteration:
                break
            except TimeoutError:
                raise SingleInferenceError(
                    f"Claude Code started no reply within {start_timeout:g}s"
                ) from None
            if isinstance(message, StreamEvent):
                if message.parent_tool_use_id is not None:
                    raise InferenceBoundaryError("a sub-agent produced model output")
                reply.stream(message.event)
                if on_stream_event is not None and reply.starts == 1:
                    on_stream_event(message.event)
                stop = reply.stop_reason
                if reply.starts == 1 and stop is not None and stop not in _COMPLETE:
                    # The reply is over for the host. Stop before Claude Code
                    # asks the model to continue it.
                    _stop_now(client)
                    cut_short = True
                    break
            elif isinstance(message, AssistantMessage):
                if message.error is not None:
                    api_error = str(message.error)
                reply.parsed_calls.extend(
                    (b.id, b.name)
                    for b in message.content
                    if isinstance(b, ToolUseBlock)
                )
            elif isinstance(message, ResultMessage):
                result = message
            elif isinstance(message, RateLimitEvent):
                rate_limits.append(dict(message.rate_limit_info.raw))
            elif isinstance(message, SystemMessage):
                if message.subtype == "init":
                    init.update(message.data)
                elif (
                    message.subtype == "compact_boundary"
                    or message.data.get("status") == "compacting"
                ):
                    # The model would answer Claude Code's summary, not the
                    # host's conversation.
                    raise InferenceBoundaryError(
                        "Claude Code compacted the conversation on its own"
                    )
    except BaseException:
        _stop_now(client)
        raise
    return cut_short, result, api_error


def _checked(
    reply: _Reply,
    result: ResultMessage | None,
    api_error: str | None,
    cut_short: bool,
    executed: list[str],
    prefix: str,
    offered: set[str],
    session_id: str,
    appended: str | None,
    extra: dict[str, Any],
) -> SingleInference:
    """The reply for the host, or the error that says why it gets none."""
    if executed:
        raise InferenceBoundaryError(
            f"Claude Code ran a host tool itself: {executed[0]}"
        )
    if reply.starts > 1:
        raise InferenceBoundaryError(
            f"Claude Code started {reply.starts} model requests, not one"
        )
    if cut_short:
        # Calls in a reply that did not finish are never handed to the host.
        return SingleInference(
            content=[b for b in reply.content() if b.get("type") != "tool_use"],
            tool_calls=[],
            stop_reason=reply.stop_reason,
            usage=reply.usage,
            model=reply.model,
            total_cost_usd=None,
            result_subtype="cut_short",
            session_id=session_id,
            message_id=reply.message_id,
            appended_text=appended,
            **extra,
        )
    if reply.broken:
        raise InferenceBoundaryError("a tool call's arguments are not a JSON object")
    if result is None:
        raise SingleInferenceError("Claude Code ended without a result")
    if reply.starts == 0 or api_error is not None or reply.stop_reason is None:
        errors = result.errors or []
        detail = result.result or (errors[0] if errors else api_error) or result.subtype
        raise SingleInferenceError(
            f"the model request did not complete: {detail}",
            status=result.api_error_status,
        )
    content = reply.content()
    calls = [b for b in content if b.get("type") == "tool_use"]
    if [(b.get("id"), b.get("name")) for b in calls] != reply.parsed_calls:
        raise InferenceBoundaryError(
            "the tool calls on the stream differ from the ones Claude Code parsed"
        )
    ids = [b.get("id") for b in calls]
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise InferenceBoundaryError(
            "the reply's tool call ids are missing or repeated"
        )
    expected = "error_max_turns" if calls else "success"
    if result.subtype != expected or (reply.stop_reason == "tool_use") != bool(calls):
        raise InferenceBoundaryError(
            f"unexpected end of run: {result.subtype} with stop reason {reply.stop_reason}"
        )
    for block in calls:
        name = block["name"]
        if name.startswith(prefix) and name[len(prefix) :] in offered:
            block["name"] = name[len(prefix) :]
    return SingleInference(
        content=content,
        tool_calls=[
            {"id": b["id"], "name": b["name"], "input": b.get("input") or {}}
            for b in calls
        ],
        stop_reason=reply.stop_reason,
        usage=reply.usage,
        model=reply.model,
        total_cost_usd=result.total_cost_usd,
        result_subtype=result.subtype,
        session_id=session_id,
        message_id=reply.message_id,
        appended_text=appended,
        result=result,
        **extra,
    )
