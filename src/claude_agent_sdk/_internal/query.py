"""Query class for handling bidirectional control protocol."""

import json
import logging
import math
import os
import re
import uuid
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Mapping
from contextlib import suppress
from typing import TYPE_CHECKING, Any, Literal, cast, get_args

import anyio
from anyio.lowlevel import checkpoint
from anyio.streams.memory import MemoryObjectSendStream

from .._errors import (
    CLIConnectionError,
    ProcessError,
    ResultError,
    _normalize_result_errors,
)
from ..types import (
    TERMINAL_TASK_STATUSES,
    PermissionMode,
    PermissionResultAllow,
    PermissionResultDeny,
    PermissionUpdate,
    SDKControlPermissionRequest,
    SDKControlRequest,
    SDKControlResponse,
    SDKControlSetPermissionModeResponse,
    SDKHookCallbackRequest,
    ToolPermissionContext,
)
from ._task_compat import TaskHandle, spawn_detached
from .sdk_mcp_bridge import SdkMcpBridge
from .transport import Transport

if TYPE_CHECKING:
    from mcp.server import Server as McpServer

    from ..types import SessionKey
    from .transcript_mirror_batcher import TranscriptMirrorBatcher

logger = logging.getLogger(__name__)

# Task types whose completion runs a follow-up turn, and which therefore may
# still need the control channel after the turn's result frame.
#
# This mirrors the set the CLI itself holds a result back for, which is
# narrower than its notion of "delegated agent work". The types left out are
# left out on purpose, and none of them is merely an oversight:
#   - background shells and monitors run indefinitely by design, so deferring
#     the close on one withholds it forever rather than briefly;
#   - teammates are long-lived too — their status stays running for their whole
#     lifetime, so they never settle the ledger;
#   - remote agents can be long-running monitors the CLI likewise refuses to
#     wait on.
# Anything added here must be a type that reliably reaches a terminal status,
# or it will hang the query (see Query._track_task_lifecycle).
DEFERRING_TASK_TYPES = frozenset({"local_agent", "local_workflow"})

# The CLI's own wait for background work once stdin is closed; the SDK bounds
# its wait for the CLI's "idle" by the same value (Query._arm_run_end_ceiling).
_RUN_END_CEILING_ENV = "CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS"
DEFAULT_RUN_END_CEILING_MS = 600_000
# The longest ceiling honored (~24.8 days), as in the TypeScript SDK, whose
# timers cannot run longer; it also keeps a huge value convertible to float.
_MAX_RUN_END_CEILING_MS = 2**31 - 1


# Integral scientific-notation spellings the CLI also reads, e.g. "1e6".
_SCI_NOTATION_RE = re.compile(r"([+-]?)(\d+)(?:\.(\d+))?[eE]([+-]?\d+)")
# Parsed magnitudes at or above this are clamped to _MAX_RUN_END_CEILING_MS
# by the sleeper anyway; parsing stops here so an absurd exponent such as
# "1e999999999" cannot make the parser build a gigantic int.
_MAX_PARSEABLE_MAGNITUDE = 10**18


def _parse_run_end_ceiling_ms(raw: Any) -> int | None:
    """Parse a run-end ceiling value; ``None`` when it is not a valid spelling.

    Accepts plain integers (with surrounding whitespace, as ``int`` does) and
    integral scientific-notation spellings the CLI also reads, such as
    ``1e6``. Non-integral and negative values are invalid.
    """
    if isinstance(raw, int):
        value = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        match = _SCI_NOTATION_RE.fullmatch(text)
        if match is None:
            try:
                value = int(text)
            except ValueError:
                return None
        else:
            try:
                sign, int_part, frac_part, exp = match.groups()
                frac_part = frac_part or ""
                coefficient = int(int_part + frac_part)
                shift = int(exp) - len(frac_part)
                if shift >= 0:
                    if sign == "-":
                        return None
                    if coefficient == 0:
                        # "0e19" is still zero; handle it before the
                        # large-shift guard so the 0 = no-limit semantics
                        # survive any exponent.
                        return 0
                    if shift > 18 or coefficient >= _MAX_PARSEABLE_MAGNITUDE:
                        # Far above the sleeper's clamp; identical downstream.
                        return _MAX_RUN_END_CEILING_MS
                    value = coefficient * 10**shift
                else:
                    if -shift > 18:
                        # coefficient / 10**k with a huge k is integral only
                        # when the coefficient itself is 0.
                        return 0 if coefficient == 0 else None
                    divisor = 10 ** (-shift)
                    if coefficient % divisor:
                        return None
                    value = coefficient // divisor
                    value = -value if sign == "-" else value
            except ValueError:
                return None
    else:
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return None
    return value if value >= 0 else None


def run_end_ceiling_ms(options_env: Mapping[str, str]) -> int:
    """Read ``CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS`` as the CLI will see it.

    ``options_env`` (``ClaudeAgentOptions.env``) overrides the inherited
    environment, as it does for the CLI subprocess. ``0`` means no limit;
    anything that is not a non-negative integer — or an integral
    scientific-notation spelling of one, such as ``1e6`` — falls back to the
    CLI's default of 10 minutes.
    """
    if _RUN_END_CEILING_ENV in options_env:
        raw: Any = options_env[_RUN_END_CEILING_ENV]
    else:
        raw = os.environ.get(_RUN_END_CEILING_ENV)
    if raw is None:
        return DEFAULT_RUN_END_CEILING_MS
    value = _parse_run_end_ceiling_ms(raw)
    return value if value is not None else DEFAULT_RUN_END_CEILING_MS


def run_end_ceiling_seconds(options_env: Mapping[str, str]) -> float | None:
    """``run_end_ceiling_ms()`` in seconds, capped at ``_MAX_RUN_END_CEILING_MS``,
    or ``None`` for ``0`` (no limit)."""
    ms = run_end_ceiling_ms(options_env)
    return min(ms, _MAX_RUN_END_CEILING_MS) / 1000 if ms > 0 else None


def is_session_state_frame(message: dict[str, Any]) -> bool:
    return (
        message.get("type") == "system"
        and message.get("subtype") == "session_state_changed"
    )


def is_host_only_frame(message: dict[str, Any]) -> bool:
    """A session-state frame the CLI sent only because the SDK asked for it.

    With ``CLAUDE_CODE_SDK_READS_SESSION_STATE`` set (and
    ``CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS`` not), the CLI marks its
    ``session_state_changed`` frames ``sdk_host_only``. The caller did not opt
    in to them, so they are hidden from ``receive_messages()``.
    """
    return is_session_state_frame(message) and message.get("sdk_host_only") is True


def starts_main_turn(message: dict[str, Any]) -> bool:
    """Whether a frame shows a main-thread turn under way.

    A ``system``/``init`` frame opens every turn. A main-thread ``assistant``
    or ``stream_event`` frame also counts, in case the ``init`` frame was
    not seen.
    """
    msg_type = message.get("type")
    if msg_type == "system":
        return message.get("subtype") == "init"
    return (
        msg_type in ("assistant", "stream_event")
        and message.get("parent_tool_use_id") is None
    )


def is_prompted_result(message: dict[str, Any]) -> bool:
    """Whether a ``result`` frame ends a turn the app's own prompt started.

    The CLI stamps a result with the ``origin`` of the input that began its
    turn: no origin for a prompt the app sent, kind ``human`` for one the app
    sent with an origin set. Any other kind (``task-notification``,
    ``channel``, ``auto-continuation``, ...) is a turn the CLI started itself.
    """
    origin = message.get("origin")
    return not isinstance(origin, dict) or origin.get("kind") in (None, "human")


def queued_turn_count(message: dict[str, Any]) -> int:
    """How many of the app's prompts were still queued in the CLI when this
    ``result`` was produced. Above 0 means at least one more turn, with its
    own result, will follow.
    """
    count = message.get("queued_turn_count")
    return count if isinstance(count, int) else 0


def _error_result_text(message: dict[str, Any]) -> str:
    """Pick the most informative text from a ``result`` frame with ``is_error``.

    Terminal errors the CLI raises itself (``error_max_turns``,
    ``error_during_execution``, ...) carry their prose in ``errors[]``. A run
    that ends on an API failure instead arrives as ``subtype: "success"`` with
    ``is_error: true``, an empty ``errors[]`` and the "API Error: ..." prose in
    ``result`` — falling back to the subtype there produced the self-
    contradictory "Claude Code returned an error result: success". Prefer
    ``errors[]``, then ``result``, then a non-success ``subtype``, then the
    HTTP status, mirroring the TypeScript SDK's choice of ``result`` for the
    ``success`` subtype.
    """
    errors = _normalize_result_errors(message.get("errors"))
    if errors:
        return "; ".join(errors)
    result = message.get("result")
    if isinstance(result, str) and result.strip():
        return result.strip()
    subtype = message.get("subtype")
    if isinstance(subtype, str) and subtype and subtype != "success":
        return subtype
    status = message.get("api_error_status")
    if status is not None:
        return f"API error (HTTP {status})"
    return "unknown error"


def _permission_updates_to_wire(
    updates: list[PermissionUpdate],
) -> list[dict[str, Any]] | None:
    """Convert the permission updates of a ``can_use_tool`` allow result.

    Returns ``None``, and logs a warning, if any update cannot be converted.
    The updates are sent all together or not at all, because the one that
    failed may be a restriction the others were meant to come with.
    """
    wire: list[dict[str, Any]] = []
    for index, update in enumerate(updates):
        try:
            wire.append(update.to_dict())
        except ValueError as e:
            logger.warning(
                "The can_use_tool callback allowed the tool call, but none of its "
                "permission updates were applied, because updated_permissions[%d] "
                "cannot be sent: %s",
                index,
                e,
            )
            return None
    return wire


def _convert_hook_output_for_cli(hook_output: dict[str, Any]) -> dict[str, Any]:
    """Convert Python-safe field names to CLI-expected field names.

    The Python SDK uses `async_` and `continue_` to avoid keyword conflicts,
    but the CLI expects `async` and `continue`. This function performs the
    necessary conversion.
    """
    converted = {}
    for key, value in hook_output.items():
        # Convert Python-safe names to JavaScript names
        if key == "async_":
            converted["async"] = value
        elif key == "continue_":
            converted["continue"] = value
        else:
            converted[key] = value
    return converted


def stamp_user_message(
    message: dict[str, Any], verbatim_prompts: bool
) -> dict[str, Any]:
    """Apply ``ClaudeAgentOptions.verbatim_prompts`` to an outgoing user message.

    Returns ``message`` unchanged when the option is off; otherwise a copy with
    ``client_composed`` set to ``True`` (overwriting any caller-supplied value)
    so the CLI delivers the text as written.
    """
    if not verbatim_prompts:
        return message
    return {**message, "client_composed": True}


class _NotifyingSendStream:
    """The send side of ``Query``'s message stream, calling ``notify`` after
    every send and on close so ``Query._receive_before`` wakes for each."""

    def __init__(
        self,
        stream: MemoryObjectSendStream[dict[str, Any]],
        notify: Callable[[], None],
    ) -> None:
        self._stream = stream
        self._notify = notify

    async def send(self, item: dict[str, Any]) -> None:
        await self._stream.send(item)
        self._notify()

    def send_nowait(self, item: dict[str, Any]) -> None:
        self._stream.send_nowait(item)
        self._notify()

    def close(self) -> None:
        self._stream.close()
        self._notify()

    def __getattr__(self, name: str) -> Any:
        # object.__getattribute__, because copy.copy() looks names up before _stream
        # is set, and self._stream would recurse. clone() and aclose() reached this
        # way do not notify.
        return getattr(object.__getattribute__(self, "_stream"), name)


class Query:
    """Handles bidirectional control protocol on top of Transport.

    This class manages:
    - Control request/response routing
    - Hook callbacks
    - Tool permission callbacks
    - Message streaming
    - Initialization handshake
    """

    def __init__(
        self,
        transport: Transport,
        is_streaming_mode: bool,
        can_use_tool: Callable[
            [str, dict[str, Any], ToolPermissionContext],
            Awaitable[PermissionResultAllow | PermissionResultDeny],
        ]
        | None = None,
        hooks: dict[str, list[dict[str, Any]]] | None = None,
        sdk_mcp_servers: dict[str, "McpServer"] | None = None,
        initialize_timeout: float = 60.0,
        agents: dict[str, dict[str, Any]] | None = None,
        exclude_dynamic_sections: bool | None = None,
        system_prompt_snapshot: bool | None = None,
        skills: list[str] | Literal["all"] | None = None,
        forward_subagent_text: bool = False,
        ask_when_auto_mode_cannot_check: bool = False,
        verbatim_prompts: bool = False,
        run_end_ceiling_ms: int = DEFAULT_RUN_END_CEILING_MS,
        read_until_idle: bool = False,
    ):
        """Initialize Query with transport and callbacks.

        Args:
            transport: Low-level transport for I/O
            is_streaming_mode: Whether using streaming (bidirectional) mode
            can_use_tool: Optional callback for tool permission requests
            hooks: Optional hook configurations
            sdk_mcp_servers: Optional SDK MCP server instances
            initialize_timeout: Timeout in seconds for the initialize request
            agents: Optional agent definitions to send via initialize
            exclude_dynamic_sections: Optional preset-prompt flag to send via
                initialize (see ``SystemPromptPreset``)
            system_prompt_snapshot: Optional system-prompt flag to send via
                initialize (see ``SystemPromptPreset.snapshot``)
            skills: Optional skill allowlist to send via initialize so the CLI
                can filter which skills are loaded into the system prompt
            forward_subagent_text: Ask the CLI (via initialize) to forward
                subagent text/thinking blocks, not just tool_use/tool_result
            ask_when_auto_mode_cannot_check: Ask the CLI (via initialize) to
                send tool calls that auto mode cannot check to
                ``can_use_tool`` instead of refusing them
            verbatim_prompts: Mark every outgoing user message
                ``client_composed`` so the CLI delivers it as written (no
                ``@path`` expansion, no slash-command dispatch)
            run_end_ceiling_ms: How long the run stays open past a result
                with no new turn while the CLI still reports ``running``;
                ``0`` waits for ``idle`` however long it takes (see
                ``run_end_ceiling_ms()``)
            read_until_idle: Prepare for ``ClaudeSDKClient.receive_response()``
                reading until the CLI reports ``idle``: keep the CLI's
                ``sdk_host_only`` session-state frames on the message stream
                (``receive_messages()`` still hides them) and give every
                prompt a ``uuid`` so results can be matched to prompts. When
                false, prompts are written unchanged and those frames dropped.
        """
        self._initialize_timeout = initialize_timeout
        self.transport = transport
        self.is_streaming_mode = is_streaming_mode
        self.can_use_tool = can_use_tool
        self.hooks = hooks or {}
        self.sdk_mcp_servers = sdk_mcp_servers or {}
        self._sdk_mcp_bridges = {
            name: SdkMcpBridge(name, server)
            for name, server in self.sdk_mcp_servers.items()
        }
        self._agents = agents
        self._exclude_dynamic_sections = exclude_dynamic_sections
        self._system_prompt_snapshot = system_prompt_snapshot
        self._skills = skills
        self._forward_subagent_text = forward_subagent_text
        self._ask_when_auto_mode_cannot_check = ask_when_auto_mode_cannot_check
        self._verbatim_prompts = verbatim_prompts
        self._run_end_ceiling_ms = run_end_ceiling_ms
        self.read_until_idle = read_until_idle

        # Control protocol state
        self.pending_control_responses: dict[str, anyio.Event] = {}
        self.pending_control_results: dict[str, dict[str, Any] | Exception] = {}
        self.hook_callbacks: dict[str, Callable[..., Any]] = {}
        self.next_callback_id = 0
        self._request_counter = 0

        # Message stream
        send_stream, self._message_receive = anyio.create_memory_object_stream[
            dict[str, Any]
        ](max_buffer_size=100)
        # Set, then replaced, whenever a frame is sent to the stream, the
        # stream closes, or track_prompt() records a prompt. receive_frame()
        # waits on it when given a deadline or a stop check.
        self._message_arrived = anyio.Event()
        self._message_send = _NotifyingSendStream(
            send_stream, self._notify_message_arrived
        )
        # Session state as of the last frame the consumer took off the stream,
        # not the reader's position, which runs ahead. None until a
        # session_state_changed frame is consumed: the CLI sends them only when
        # asked, and CLIs too old to know CLAUDE_CODE_SDK_READS_SESSION_STATE
        # never do.
        self.consumed_session_state: str | None = None
        # Uuids of prompts written and not yet answered, oldest first. An
        # entry is removed when a result that answers it is taken off the
        # stream. The value turns True when the CLI reports that it is done
        # with the prompt; the entry then goes at the next result or idle,
        # answered or not.
        self._pending_prompts: dict[str, bool] = {}
        self.prompts_written = 0
        # prompts_written when the last result that answered a prompt was
        # taken off the stream.
        self._written_at_last_answer = 0
        # Whether any result so far has listed the prompts it answered
        # (user_message_uuids). Once one has, only those lists count.
        self._results_list_prompts = False
        # Whether the last result taken off the stream answered a prompt.
        self.last_result_answered_prompt = False
        # Whether interrupt() has been called since that result was taken off.
        self.interrupted = False
        self._read_task: TaskHandle | None = None
        self._child_tasks: set[TaskHandle] = set()
        self._inflight_requests: dict[str, TaskHandle] = {}
        self._initialized = False
        self._closed = False
        self._initialization_result: dict[str, Any] | None = None

        # Set when the run is over, so the stdin-closing waiter can wake; see
        # _read_messages and _inflight_tasks below (#1088, #1190). Work the CLI
        # takes up after the run ended swaps in a fresh event (_reopen_run).
        self._run_ended_event = anyio.Event()
        self._result_received = False
        # True once stream_input, having written no prompt, waits for a run the
        # CLI reported (_cli_has_run_under_way). "idle" then ends the run even
        # without a result.
        self._waits_without_prompt = False
        # The CLI's latest session_state_changed state, or None while it sends
        # none (a CLI too old to honor CLAUDE_CODE_SDK_READS_SESSION_STATE).
        # A CLI that reports state stays "running" while a background agent
        # is live or its completion is still to be handled, and reports
        # "idle" once no further turn is owed.
        self._session_state: str | None = None
        # Ends the run if no new turn starts within the ceiling after a result
        # (_arm_run_end_ceiling). The generation tells a sleeper that fired
        # after it was cleared or re-armed to stand down.
        self._run_end_ceiling_task: TaskHandle | None = None
        self._run_end_ceiling_generation = 0
        # A main-thread turn is under way (its assistant/stream_event frames
        # have started and its result has not arrived): the ceiling counts
        # only the wait between turns, so it is not armed meanwhile.
        self._turn_in_progress = False
        # Set once stdin is closed or the reader is gone: the run then stays
        # ended, since nothing can wait on a reopened one.
        self._run_final = False
        # Task IDs of started-but-not-finished tasks. A result frame only ends
        # one turn, not the run: background tasks keep running past it and
        # still need stdin for hook/SDK-MCP control responses (see #1088), so
        # a result that arrives while this set is non-empty must not close
        # stdin.
        self._inflight_tasks: set[str] = set()
        # Set to the result payload when the most recent message is a result
        # with is_error=True. Used to replace the generic "exit code 1"
        # ProcessError with a ResultError carrying what the CLI already
        # reported. Mirrors the TypeScript SDK's `lastErrorResultText`
        # (Query.ts), but keeps the whole payload rather than just the text.
        self._last_error_result: dict[str, Any] | None = None

        # SessionStore mirroring (set via set_transcript_mirror_batcher)
        self._transcript_mirror_batcher: TranscriptMirrorBatcher | None = None

    def set_transcript_mirror_batcher(self, batcher: "TranscriptMirrorBatcher") -> None:
        """Attach a batcher that receives ``transcript_mirror`` frames.

        When set, the read loop peels ``transcript_mirror`` frames off stdout
        (they are not yielded to consumers), enqueues them on the batcher, and
        flushes before yielding each ``result`` message.
        """
        self._transcript_mirror_batcher = batcher

    def report_mirror_error(self, key: "SessionKey | None", error: str) -> None:
        """Surface a :meth:`SessionStore.append` failure as a system message.

        Called from the batcher's ``on_error`` once a batch has been dropped
        (after its retries, or after a single timed-out attempt), so this is
        the consumer's only signal.
        Non-blocking — if the message buffer is full the error is logged and
        dropped rather than back-pressuring the read loop.
        """
        msg: dict[str, Any] = {
            "type": "system",
            "subtype": "mirror_error",
            "error": error,
            "key": key,
            "uuid": str(uuid.uuid4()),
            "session_id": key.get("session_id", "") if key else "",
        }
        try:
            self._message_send.send_nowait(msg)
        except Exception as e:  # pragma: no cover - buffer-full edge case
            logger.warning("Dropping mirror_error message (buffer full): %s", e)

    def _notify_message_arrived(self) -> None:
        self._message_arrived.set()
        self._message_arrived = anyio.Event()

    def track_prompt(self, message: dict[str, Any]) -> dict[str, Any]:
        """With ``read_until_idle``, record a message about to be written to the
        CLI and return what to write; otherwise return it unchanged.

        A ``user`` message gets a new ``uuid`` unless it has a non-empty string
        one (the CLI takes it as the client's id for the message), and counts
        as unanswered until a result answers it (see ``_account_result``).
        Also wakes a ``receive_frame()`` waiting with a ``stop`` check, so a
        response waiting past its result can end before the new prompt's turn.
        """
        if not self.read_until_idle or message.get("type") != "user":
            return message
        prompt_uuid = message.get("uuid")
        if not isinstance(prompt_uuid, str) or not prompt_uuid:
            prompt_uuid = str(uuid.uuid4())
            message = {**message, "uuid": prompt_uuid}
        # A message that can't be written must not count as a prompt: raise first.
        json.dumps(message)
        self._pending_prompts[prompt_uuid] = False
        self.prompts_written += 1
        self._notify_message_arrived()
        return message

    @property
    def unanswered_prompts(self) -> int:
        """Prompts written that no result taken off the stream has answered and
        the CLI has not dropped."""
        return len(self._pending_prompts)

    @property
    def background_agents_running(self) -> bool:
        """Whether a background agent or workflow the reader saw start has not
        finished yet (see ``_track_task_lifecycle``)."""
        return bool(self._inflight_tasks)

    def _account_result(self, message: dict[str, Any]) -> None:
        """Take the prompts a result answers off ``_pending_prompts``."""
        listed = message.get("user_message_uuids")
        if not isinstance(listed, list):
            single = message.get("user_message_uuid")
            listed = [single] if isinstance(single, str) else None
        if listed is not None:
            # Every prompt the turn consumed: a batch the CLI merged into it
            # and any prompt folded into it mid-turn.
            self._results_list_prompts = True
            answered = False
            for prompt_uuid in listed:
                if (
                    isinstance(prompt_uuid, str)
                    and prompt_uuid in self._pending_prompts
                ):
                    del self._pending_prompts[prompt_uuid]
                    answered = True
        elif self._results_list_prompts:
            # This CLI names the prompts each turn answers, so a result
            # naming none answers none of ours.
            answered = False
        else:
            # Older CLIs name no prompts; count one per prompted result.
            answered = is_prompted_result(message)
            if answered and self._pending_prompts:
                del self._pending_prompts[next(iter(self._pending_prompts))]
        self.last_result_answered_prompt = answered
        if answered:
            self._written_at_last_answer = self.prompts_written
        self._drop_finished_prompts()

    def _note_finished_prompt(self, message: dict[str, Any]) -> None:
        """Note the prompt a ``command_lifecycle`` frame says the CLI is done with.

        No result names a prompt the CLI drops, such as one sent during a turn
        and blocked by a ``UserPromptSubmit`` hook. Left in ``_pending_prompts``,
        it would end every later response at its first result. It is removed
        at the next result or ``idle``, not here, because the result that names
        a prompt taken in mid-turn comes after this frame.
        """
        prompt_uuid = message.get("command_uuid")
        if (
            message.get("state") in ("completed", "cancelled", "discarded")
            and isinstance(prompt_uuid, str)
            and prompt_uuid in self._pending_prompts
        ):
            self._pending_prompts[prompt_uuid] = True

    def _drop_finished_prompts(self) -> None:
        self._pending_prompts = {
            prompt_uuid: False
            for prompt_uuid, finished in self._pending_prompts.items()
            if not finished
        }

    async def initialize(self) -> dict[str, Any] | None:
        """Initialize control protocol if in streaming mode.

        Returns:
            Initialize response with supported commands, or None if not streaming
        """
        if not self.is_streaming_mode:
            return None

        # Build hooks configuration for initialization
        hooks_config: dict[str, Any] = {}
        blocks_on_failure = False
        if self.hooks:
            for event, matchers in self.hooks.items():
                if matchers:
                    hooks_config[event] = []
                    for matcher in matchers:
                        callback_ids = []
                        for callback in matcher.get("hooks", []):
                            callback_id = f"hook_{self.next_callback_id}"
                            self.next_callback_id += 1
                            self.hook_callbacks[callback_id] = callback
                            callback_ids.append(callback_id)
                        hook_matcher_config: dict[str, Any] = {
                            "matcher": matcher.get("matcher"),
                            "hookCallbackIds": callback_ids,
                        }
                        if matcher.get("timeout") is not None:
                            hook_matcher_config["timeout"] = matcher.get("timeout")
                        if matcher.get("on_failure") is not None:
                            hook_matcher_config["onFailure"] = matcher.get("on_failure")
                            # The CLI reads an unknown value as "block".
                            blocks_on_failure |= matcher.get("on_failure") != "continue"
                        hooks_config[event].append(hook_matcher_config)

        # Send initialize request
        request: dict[str, Any] = {
            "subtype": "initialize",
            "hooks": hooks_config if hooks_config else None,
        }
        if self._agents:
            request["agents"] = self._agents
        if self._exclude_dynamic_sections is not None:
            request["excludeDynamicSections"] = self._exclude_dynamic_sections
        if self._system_prompt_snapshot is not None:
            request["systemPromptSnapshot"] = self._system_prompt_snapshot
        # 'all' and omitted are equivalent at the wire level (no filter), so
        # only send the field when it's an explicit list.
        if isinstance(self._skills, list):
            request["skills"] = self._skills
        if self._forward_subagent_text:
            request["forwardSubagentText"] = True
        if self._ask_when_auto_mode_cannot_check:
            request["askWhenAutoModeCannotCheck"] = True

        # Use longer timeout for initialize since MCP servers may take time to start
        response = await self._send_control_request(
            request, timeout=self._initialize_timeout
        )
        # A guard set to fail closed would fail open or never run. A responder
        # that doesn't honor onFailure, such as a CLI that predates it, drops the
        # field and answers normally. hooks_applied: false means nothing
        # registered these callbacks, as on a process that was already running.
        if blocks_on_failure:
            if not response.get("hook_on_failure_supported"):
                raise CLIConnectionError(
                    "The process answering initialize does not honor on_failure "
                    "on hook matchers, so a hook that fails would not block. "
                    'Update Claude Code if it is old, or remove on_failure="block" '
                    "from your hooks."
                )
            if response.get("hooks_applied") is False:
                raise CLIConnectionError(
                    "This session was already running and did not register your "
                    'hooks, so a hook set to on_failure="block" would never run. '
                    'Start a new session, or remove on_failure="block" from your '
                    "hooks."
                )
        self._initialized = True
        self._initialization_result = response  # Store for later access
        return response

    async def start(self) -> None:
        """Start reading messages from transport."""
        if self._read_task is None:
            self._read_task = spawn_detached(self._read_messages())

    def spawn_task(self, coro: Any) -> TaskHandle:
        """Spawn a child task that will be cancelled on close()."""
        task = spawn_detached(coro)
        self._child_tasks.add(task)
        task.add_done_callback(self._child_tasks.discard)
        return task

    def _spawn_control_request_handler(self, request: SDKControlRequest) -> None:
        """Spawn a control request handler and track it for cancellation."""
        req_id = request["request_id"]
        task = self.spawn_task(self._handle_control_request(request))
        self._inflight_requests[req_id] = task

        def _done(_t: TaskHandle) -> None:
            self._inflight_requests.pop(req_id, None)

        task.add_done_callback(_done)

    async def _read_messages(self) -> None:
        """Read messages from transport and route them."""
        try:
            async for message in self.transport.read_messages():
                if self._closed:
                    break

                msg_type = message.get("type")

                # Route control messages
                if msg_type == "control_response":
                    response = message.get("response", {})
                    request_id = response.get("request_id")
                    if request_id in self.pending_control_responses:
                        event = self.pending_control_responses[request_id]
                        if response.get("subtype") == "error":
                            self.pending_control_results[request_id] = Exception(
                                response.get("error", "Unknown error")
                            )
                        else:
                            self.pending_control_results[request_id] = response
                        event.set()
                    continue

                elif msg_type == "control_request":
                    # Handle incoming control requests from CLI
                    # Cast message to SDKControlRequest for type safety
                    request: SDKControlRequest = message  # type: ignore[assignment]
                    if not self._closed:
                        self._spawn_control_request_handler(request)
                    continue

                elif msg_type == "control_cancel_request":
                    cancel_id = message.get("request_id")
                    if cancel_id:
                        inflight = self._inflight_requests.pop(cancel_id, None)
                        if inflight:
                            inflight.cancel()
                    continue

                elif msg_type == "transcript_mirror":
                    # SessionStore write path: peel mirror frames off stdout
                    # and hand to the batcher; do NOT yield to consumers.
                    if self._transcript_mirror_batcher is not None:
                        self._transcript_mirror_batcher.enqueue(
                            message["filePath"], message["entries"]
                        )
                    continue

                # Track task lifecycle frames so results can tell "one turn
                # ended" apart from "the run is done" (see #1088).
                if msg_type == "system":
                    had_tasks_in_flight = bool(self._inflight_tasks)
                    self._track_task_lifecycle(message)
                    if had_tasks_in_flight and not self._inflight_tasks:
                        # The ceiling left the last tracked agent alone; the
                        # wait between turns starts over now that it settled.
                        self._rearm_run_end_ceiling_between_turns()
                    if message.get("subtype") == "session_state_changed":
                        self._on_session_state(message.get("state"))
                        # Frames the CLI sent only because the transport asked
                        # for them (CLAUDE_CODE_SDK_READS_SESSION_STATE); the
                        # caller did not opt in. Kept only for
                        # receive_response() to read until idle; see
                        # read_until_idle.
                        if is_host_only_frame(message) and not self.read_until_idle:
                            continue

                # Track results for proper stream closure
                if msg_type == "result":
                    # Flush pending transcript mirror entries before yielding
                    # result so consumers observing the result can rely on the
                    # SessionStore being up to date for this turn.
                    if self._transcript_mirror_batcher is not None:
                        await self._transcript_mirror_batcher.flush()
                    self._result_received = True
                    self._turn_in_progress = False
                    # A result ends a turn, not necessarily the run: a
                    # background agent that finished just before it still
                    # wakes the session for another turn, whose hook,
                    # permission and SDK MCP requests need stdin. A CLI that
                    # reports session state stays "running" while such a turn
                    # is owed, so wait for "idle" (some hosts send it just
                    # before the result). Without state events the result is
                    # all there is to go on.
                    if (
                        self._session_state in (None, "idle")
                        or not self._has_bidirectional_needs()
                    ):
                        self._maybe_end_run()
                    elif self._session_state != "requires_action":
                        # While the SDK is still answering a request the
                        # ceiling waits for the "running" that follows.
                        self._arm_run_end_ceiling()
                    if message.get("is_error"):
                        self._last_error_result = message
                    else:
                        self._last_error_result = None
                elif not (
                    msg_type == "system"
                    and message.get("subtype") == "session_state_changed"
                ):
                    # Anything other than the post-turn session_state_changed
                    # marker means the conversation moved on; a ProcessError
                    # now is a fresh crash, not the expected exit from a prior
                    # error result. Mirrors the TypeScript SDK's reset logic.
                    self._last_error_result = None
                    # A main-thread turn is under way, so the ceiling stops
                    # (it counts only the wait between turns, as the CLI's
                    # does) and the run reopens even if the ceiling ended it
                    # while no state changed.
                    if (
                        msg_type in ("assistant", "stream_event")
                        and message.get("parent_tool_use_id") is None
                    ):
                        self._turn_in_progress = True
                        self._reopen_run()
                        self._clear_run_end_ceiling()

                # Regular SDK messages go to the stream
                await self._message_send.send(message)

        except anyio.get_cancelled_exc_class():
            # Task was cancelled - this is expected behavior
            logger.debug("Read task cancelled")
            raise  # Re-raise to properly handle cancellation
        except Exception as e:
            # When the CLI emits a result with is_error=True (e.g.
            # error_max_turns, error_during_execution, or an API failure) it
            # then exits non-zero on purpose, for shell-script consumers. The
            # trailing ProcessError carries no information beyond "exit code
            # 1" — replace it with a ResultError carrying what the CLI already
            # reported so the exception is actionable and typed. Mirrors the
            # TypeScript SDK (Query.ts readMessages).
            pending_error: Exception = e
            if isinstance(e, ProcessError) and self._last_error_result is not None:
                error_text = (
                    f"Claude Code returned an error result: "
                    f"{_error_result_text(self._last_error_result)}"
                )
                # stderr deliberately not carried over: the transport's value is
                # a generic placeholder, and the result text is the real cause.
                pending_error = ResultError(
                    error_text, data=self._last_error_result, exit_code=e.exit_code
                )
                pending_error.__cause__ = e
                logger.debug(
                    "Replacing ProcessError (exit code %s) with ResultError",
                    e.exit_code,
                )
            else:
                error_text = str(e)
                logger.error(f"Fatal error in message reader: {e}")
            # Signal all pending control requests so they fail fast instead of
            # timing out. This includes an `initialize` still in flight when the
            # CLI reports an error result during startup (e.g. a refused
            # resume), so that path sees the same actionable text.
            for request_id, event in list(self.pending_control_responses.items()):
                if request_id not in self.pending_control_results:
                    self.pending_control_results[request_id] = pending_error
                    event.set()
            # Put the error in the stream so iterators can raise it. The typed
            # exception rides along so receive_messages() re-raises it as-is
            # (ResultError / ProcessError with its exit code,
            # CLIJSONDecodeError, ...) instead of flattening it to a bare
            # Exception(str).
            await self._message_send.send(
                {"type": "error", "error": error_text, "exception": pending_error}
            )
        finally:
            # Flush any remaining transcript mirror entries before closing so
            # an early stdout EOF or transport error doesn't drop entries
            # batched this turn. flush() never raises. Shielded so the await
            # still runs when this finally is reached via cancellation.
            if self._transcript_mirror_batcher is not None:
                with anyio.CancelScope(shield=True):
                    await self._transcript_mirror_batcher.flush()
            # Unblock any waiters (e.g. string-prompt path waiting for the end
            # of the run) so they don't stall on early exit.
            self._run_final = True
            self._end_run()
            # Always signal end of stream. send_nowait: trio's level-triggered
            # cancellation would re-raise Cancelled at an await checkpoint
            # here, dropping the sentinel and leaving receive_messages() hung.
            # close() is the fallback for the buffer-full case where
            # send_nowait raises WouldBlock — receivers then exit on
            # EndOfStream after draining.
            with suppress(anyio.WouldBlock):
                self._message_send.send_nowait({"type": "end"})
            self._message_send.close()

    async def _handle_control_request(self, request: SDKControlRequest) -> None:
        """Handle incoming control request from CLI."""
        request_id = request["request_id"]
        request_data = request["request"]
        subtype = request_data["subtype"]

        try:
            response_data: dict[str, Any] = {}

            if subtype == "can_use_tool":
                permission_request: SDKControlPermissionRequest = request_data  # type: ignore[assignment]
                original_input = permission_request["input"]
                # Handle tool permission request
                if not self.can_use_tool:
                    raise Exception("canUseTool callback is not provided")

                context = ToolPermissionContext(
                    signal=None,  # TODO: Add abort signal support
                    suggestions=[
                        PermissionUpdate.from_dict(s)
                        for s in (
                            permission_request.get("permission_suggestions") or []
                        )
                    ],
                    tool_use_id=permission_request.get("tool_use_id"),
                    agent_id=permission_request.get("agent_id"),
                    blocked_path=permission_request.get("blocked_path"),
                    decision_reason=permission_request.get("decision_reason"),
                    title=permission_request.get("title"),
                    display_name=permission_request.get("display_name"),
                    description=permission_request.get("description"),
                    auto_mode_unchecked=(
                        permission_request.get("auto_mode_unchecked") is True
                    ),
                )

                tool_name = permission_request["tool_name"]
                response = await self.can_use_tool(
                    tool_name,
                    permission_request["input"],
                    context,
                )

                # Convert PermissionResult to expected dict format
                if isinstance(response, PermissionResultAllow):
                    response_data = {
                        "behavior": "allow",
                        "updatedInput": (
                            response.updated_input
                            if response.updated_input is not None
                            else original_input
                        ),
                    }
                    if response.updated_permissions is not None:
                        updates = _permission_updates_to_wire(
                            response.updated_permissions
                        )
                        if updates is not None:
                            response_data["updatedPermissions"] = updates
                elif isinstance(response, PermissionResultDeny):
                    # Claude Code can put this message in an error tool result, and the
                    # API refuses one with empty content.
                    deny_message = response.message
                    if not deny_message or deny_message.isspace():
                        deny_message = f"Permission to use {tool_name} has been denied."
                    response_data = {"behavior": "deny", "message": deny_message}
                    if response.interrupt:
                        response_data["interrupt"] = response.interrupt
                else:
                    raise TypeError(
                        f"Tool permission callback must return PermissionResult (PermissionResultAllow or PermissionResultDeny), got {type(response)}"
                    )

            elif subtype == "hook_callback":
                hook_callback_request: SDKHookCallbackRequest = request_data  # type: ignore[assignment]
                # Handle hook callback
                callback_id = hook_callback_request["callback_id"]
                callback = self.hook_callbacks.get(callback_id)
                if not callback:
                    raise Exception(f"No hook callback found for ID: {callback_id}")

                hook_output = await callback(
                    request_data.get("input"),
                    request_data.get("tool_use_id"),
                    {"signal": None},  # TODO: Add abort signal support
                )
                # Convert Python-safe field names (async_, continue_) to CLI-expected names (async, continue)
                response_data = _convert_hook_output_for_cli(hook_output)

            elif subtype == "mcp_message":
                # Handle SDK MCP request
                server_name = request_data.get("server_name")
                mcp_message = request_data.get("message")

                if not server_name or not mcp_message:
                    raise Exception("Missing server_name or message for MCP request")

                # Type narrowing - we've verified these are not None above
                assert isinstance(server_name, str)
                assert isinstance(mcp_message, dict)
                mcp_response = await self._handle_sdk_mcp_request(
                    server_name, mcp_message
                )
                if mcp_response is None:
                    # JSON-RPC notifications get no reply, but the control
                    # request that carried one still expects an ack.
                    mcp_response = {"jsonrpc": "2.0", "result": {}}
                response_data = {"mcp_response": mcp_response}

            else:
                raise Exception(f"Unsupported control request subtype: {subtype}")

            # Send success response
            success_response: SDKControlResponse = {
                "type": "control_response",
                "response": {
                    "subtype": "success",
                    "request_id": request_id,
                    "response": response_data,
                },
            }
            await self.transport.write(json.dumps(success_response) + "\n")

        except anyio.get_cancelled_exc_class():
            # Request was cancelled via control_cancel_request; the CLI has
            # already abandoned this request, so don't write a response.
            raise
        except Exception as e:
            # Send error response
            error_response: SDKControlResponse = {
                "type": "control_response",
                "response": {
                    "subtype": "error",
                    "request_id": request_id,
                    "error": str(e),
                },
            }
            await self.transport.write(json.dumps(error_response) + "\n")

    async def _send_control_request(
        self, request: dict[str, Any], timeout: float = 60.0
    ) -> dict[str, Any]:
        """Send control request to CLI and wait for response.

        Args:
            request: The control request to send
            timeout: Timeout in seconds to wait for response (default 60s)
        """
        if not self.is_streaming_mode:
            raise Exception("Control requests require streaming mode")

        # Generate unique request ID
        self._request_counter += 1
        request_id = f"req_{self._request_counter}_{os.urandom(4).hex()}"

        # Create event for response
        event = anyio.Event()
        self.pending_control_responses[request_id] = event

        # Build and send request
        control_request = {
            "type": "control_request",
            "request_id": request_id,
            "request": request,
        }

        await self.transport.write(json.dumps(control_request) + "\n")

        # Wait for response
        try:
            with anyio.fail_after(timeout):
                await event.wait()

            result = self.pending_control_results.pop(request_id)
            self.pending_control_responses.pop(request_id, None)

            if isinstance(result, Exception):
                raise result

            response_data = result.get("response", {})
            return response_data if isinstance(response_data, dict) else {}
        except TimeoutError as e:
            self.pending_control_responses.pop(request_id, None)
            self.pending_control_results.pop(request_id, None)
            raise Exception(f"Control request timeout: {request.get('subtype')}") from e

    async def _handle_sdk_mcp_request(
        self, server_name: str, message: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Route a JSON-RPC message from the CLI to the named SDK MCP server.

        Returns the JSON-RPC response for requests, or ``None`` when the
        message was a notification or response and there is nothing to send
        back. A message that cannot be delivered at all (unknown server,
        malformed JSON-RPC, a session that went away underneath it) is
        answered with a JSON-RPC error so the CLI's MCP client can fail that
        one request.
        """
        bridge = self._sdk_mcp_bridges.get(server_name)
        if bridge is None:
            return {
                "jsonrpc": "2.0",
                "id": message.get("id"),
                "error": {
                    "code": -32601,
                    "message": f"Server '{server_name}' not found",
                },
            }
        try:
            return await bridge.handle(message)
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": message.get("id"),
                "error": {"code": -32603, "message": str(e) or type(e).__name__},
            }

    async def get_mcp_status(self) -> dict[str, Any]:
        """Get current MCP server connection status."""
        return await self._send_control_request({"subtype": "mcp_status"})

    async def get_context_usage(self) -> dict[str, Any]:
        """Get a breakdown of current context window usage by category."""
        return await self._send_control_request({"subtype": "get_context_usage"})

    async def interrupt(self) -> None:
        """Send interrupt control request."""
        self.interrupted = True
        await self._send_control_request({"subtype": "interrupt"})

    async def set_permission_mode(
        self, mode: PermissionMode
    ) -> SDKControlSetPermissionModeResponse | None:
        """Change permission mode. See ``ClaudeSDKClient.set_permission_mode()``."""
        response = await self._send_control_request(
            {
                "subtype": "set_permission_mode",
                "mode": mode,
            }
        )
        current = response.get("mode")
        # "manual" is Claude Code's alias for "default".
        if current == "manual":
            current = "default"
        if current in get_args(PermissionMode):
            return {"mode": cast(PermissionMode, current)}
        return None

    async def set_model(self, model: str | None) -> None:
        """Change the AI model."""
        await self._send_control_request(
            {
                "subtype": "set_model",
                "model": model,
            }
        )

    async def rewind_files(self, user_message_id: str) -> None:
        """Rewind tracked files to their state at a specific user message.

        Requires file checkpointing to be enabled via the `enable_file_checkpointing` option.

        Args:
            user_message_id: UUID of the user message to rewind to
        """
        await self._send_control_request(
            {
                "subtype": "rewind_files",
                "user_message_id": user_message_id,
            }
        )

    async def reconnect_mcp_server(self, server_name: str) -> None:
        """Reconnect a disconnected or failed MCP server.

        Args:
            server_name: The name of the MCP server to reconnect
        """
        await self._send_control_request(
            {
                "subtype": "mcp_reconnect",
                "serverName": server_name,
            }
        )

    async def toggle_mcp_server(self, server_name: str, enabled: bool) -> None:
        """Enable or disable an MCP server.

        Args:
            server_name: The name of the MCP server to toggle
            enabled: Whether the server should be enabled
        """
        await self._send_control_request(
            {
                "subtype": "mcp_toggle",
                "serverName": server_name,
                "enabled": enabled,
            }
        )

    async def stop_task(self, task_id: str) -> None:
        """Stop a running task.

        Args:
            task_id: The task ID from task_notification events
        """
        await self._send_control_request(
            {
                "subtype": "stop_task",
                "task_id": task_id,
            }
        )

    def _track_task_lifecycle(self, message: dict[str, Any]) -> None:
        """Track in-flight tasks from ``system`` task lifecycle frames.

        ``task_started`` marks a task in flight; ``task_notification`` or a
        ``task_updated`` patch with a terminal status clears it. Terminal
        completion can arrive as either frame (not every terminal task emits
        a notification), so both are handled; ``discard`` keeps the pair
        idempotent.

        This is a mitigation, not a complete answer to #1088. An empty set
        means "nothing we know of is running", which is not the same as "the
        run is over": a task that settles *before* the turn's result frame
        leaves the set empty at that result, even though the completion may
        still wake the parent for a continuation turn (#1190). No ledger can
        close that gap; the CLI's session state does (see _read_messages),
        and this ledger remains the guard for CLIs that do not report it.

        Only delegated agent work is tracked (``DEFERRING_TASK_TYPES``). A
        background *shell* — ``Bash(run_in_background=True)`` on a dev server or
        ``tail -f`` — is also reported through these frames, but it may never
        reach a terminal status, and the CLI in stream-json mode only exits on
        stdin EOF. Tracking one would therefore withhold the close forever
        rather than briefly: no terminal frame, no process exit, so not even the
        reader's ``finally`` runs. Agent tasks are the ones whose completion
        wakes the parent for the follow-up turn this relies on; shells and
        monitors are bounded by the CLI's own post-close cleanup instead.

        ``background_tasks_changed`` is deliberately *not* consumed, in either
        direction. Its payload is the live *background* set, while a subagent is
        registered in the foreground and only flips to backgrounded later,
        without a second ``task_started``. So the snapshot omits tracked work
        that is still running: narrowing against it would drop an agent that
        goes on to outlive its turn, which is the very close-too-early bug this
        method exists to prevent. Widening from it is no better — the snapshot
        spans every background task type and carries nothing marking an
        observer agent, whose start and terminal frames are both suppressed, so
        it could admit an id no later frame ever clears. The lifecycle frames
        are the only self-consistent source here (see #1088).
        """
        subtype = message.get("subtype")
        task_id = message.get("task_id")
        if not task_id:
            return
        if subtype == "task_started":
            if message.get("task_type") in DEFERRING_TASK_TYPES:
                self._inflight_tasks.add(task_id)
        elif subtype == "task_notification":
            self._inflight_tasks.discard(task_id)
        elif subtype == "task_updated":
            patch = message.get("patch")
            status = patch.get("status") if isinstance(patch, dict) else None
            if status in TERMINAL_TASK_STATUSES:
                self._inflight_tasks.discard(task_id)

    def _on_session_state(self, state: Any) -> None:
        """Track the CLI's ``session_state_changed`` state (#1190)."""
        self._session_state = state
        if state == "idle":
            if self._result_received or self._waits_without_prompt:
                self._maybe_end_run()
            return
        # Work the CLI took up after the run ended (a finished background task
        # woke it) reopens the run until the next "idle".
        self._reopen_run()
        if state == "requires_action":
            # The host is answering a request; stdin must outlast it.
            self._clear_run_end_ceiling()
        else:
            self._rearm_run_end_ceiling_between_turns()

    def _maybe_end_run(self) -> None:
        """End the run unless a tracked background task is still in flight.

        One turn ended, but background tasks that are still running may need
        hook/SDK-MCP control responses over stdin; closing it now silently
        disables hooks and fails SDK-MCP calls with "Stream closed" (#1088).
        Each task completion wakes the parent for a follow-up turn, so a later
        result (or "idle") ends the run then. A CLI that reports session state
        never reports "idle" with an agent still live, so this matters for
        CLIs that report "idle" at every turn end or not at all.
        """
        if self._inflight_tasks:
            logger.debug(
                "Turn ended with %d task(s) in flight; keeping stdin open",
                len(self._inflight_tasks),
            )
            return
        self._end_run()

    def _end_run(self) -> None:
        """The run is over: wake the stdin-closing waiter. Idempotent."""
        self._clear_run_end_ceiling()
        self._run_ended_event.set()

    def _reopen_run(self) -> None:
        """Reopen an ended run for work that started after it ended.

        A waiter the ended run already woke still closes stdin; this makes a
        later wait (``stream_input``'s, once its prompts are all written)
        wait for the new work too. Once stdin is closed, or the reader is
        gone, the run stays ended.
        """
        if self._run_ended_event.is_set() and not self._run_final:
            self._run_ended_event = anyio.Event()

    def _arm_run_end_ceiling(self) -> None:
        """End the run anyway once the ceiling passes with no new turn.

        The CLI's own background-wait ceiling only counts once stdin is
        closed, so without this work that never finishes would hold
        "running", and stdin, open forever. It counts only the wait between
        turns: restarted at each result and whenever the CLI reports
        "running" again, cleared by main-thread turn activity and by
        "requires_action", and never armed while a turn is under way.
        """
        self._clear_run_end_ceiling()
        if (
            self._run_end_ceiling_ms <= 0
            or self._run_ended_event.is_set()
            or self._run_final
            # A frame read while close() is under way (the result branch
            # awaits a mirror flush) must not leave a sleeper behind.
            or self._closed
            or self._turn_in_progress
            or not self._has_bidirectional_needs()
        ):
            return
        self._run_end_ceiling_task = self.spawn_task(
            self._end_run_at_ceiling(self._run_end_ceiling_generation)
        )

    def _rearm_run_end_ceiling_between_turns(self) -> None:
        """Restart the ceiling if the run is between turns, past a result,
        with the CLI still reporting work ("running")."""
        if self._result_received and self._session_state not in (
            None,
            "idle",
            "requires_action",
        ):
            self._arm_run_end_ceiling()

    async def _end_run_at_ceiling(self, generation: int) -> None:
        await anyio.sleep(min(self._run_end_ceiling_ms, _MAX_RUN_END_CEILING_MS) / 1000)
        # Cleared or re-armed while this sleeper was already waking up.
        if generation != self._run_end_ceiling_generation:
            return
        self._run_end_ceiling_task = None
        if self._inflight_tasks:
            # A tracked background agent is still running and may still need
            # stdin for its hook, permission and SDK MCP requests (#1088), so
            # it is not cut off, as without session state. The ceiling starts
            # over once it settles (_read_messages).
            logger.debug(
                "No 'idle' %dms after the last result, but %d tracked task(s) "
                "still in flight; keeping stdin open",
                self._run_end_ceiling_ms,
                len(self._inflight_tasks),
            )
            return
        logger.debug(
            "No 'idle' %dms after the last result; ending the run",
            self._run_end_ceiling_ms,
        )
        self._end_run()

    def _clear_run_end_ceiling(self) -> None:
        self._run_end_ceiling_generation += 1
        task, self._run_end_ceiling_task = self._run_end_ceiling_task, None
        if task is not None:
            task.cancel()

    def _has_bidirectional_needs(self) -> bool:
        """Whether the CLI may still send control requests that need a reply.

        SDK MCP servers, hooks, and the ``can_use_tool`` permission callback
        are all served over the control protocol: the CLI writes a
        ``control_request`` to stdout and blocks until the SDK writes the
        matching ``control_response`` to stdin. Closing stdin while any of
        these are configured makes every later request fail CLI-side with
        "Stream closed". Mirrors the TypeScript SDK's ``hasBidirectionalNeeds``.
        """
        return bool(self.sdk_mcp_servers or self.hooks or self.can_use_tool)

    def _cli_has_run_under_way(self) -> bool:
        """Whether the CLI reports a run, such as a deferred tool call it reruns.

        A run is under way if the latest session_state_changed message says
        "running" or "requires_action". Before one has been read, the
        initialize response decides, with ``resumes_deferred_tool: true`` or
        one of those states as its ``session_state``.
        """
        state = self._session_state
        if state is None:
            result = self._initialization_result or {}
            if result.get("resumes_deferred_tool") is True:
                return True
            state = result.get("session_state")
        return state in ("running", "requires_action")

    async def wait_for_result_and_end_input(self) -> None:
        """Wait for the end of the run (if needed) then close stdin.

        If SDK MCP servers, hooks, or a ``can_use_tool`` callback require
        bidirectional communication, keeps stdin open until the run ends: the
        CLI's "idle" session state after a result (any "idle" when stream_input
        wrote no prompt), or, from a CLI that reports no session state, the
        first result with no tracked tasks in flight. A result frame ends one
        turn, not necessarily the run: background tasks keep running past it,
        or have just finished and still wake the parent for a follow-up turn,
        and those turns need stdin for control responses (#1088, #1190).

        The wait is bounded between turns: if the CLI still reports
        "running" ``CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS`` (10 minutes by
        default, ``0`` for no limit) after a result with no new turn, the run
        ends anyway (``_arm_run_end_ceiling``). A turn under way, a request
        the SDK is still answering and a tracked background agent still in
        flight (#1088) stop that clock. The event is guaranteed to fire: when
        the run ends as above, or in _read_messages' finally block if the
        process exits early.

        Known limitation: from a CLI that reports no session state, a result
        for an earlier prompt of an ``AsyncIterable`` still ends the run even
        when a later prompt is already queued CLI-side, so control requests
        from that later turn can find stdin closed. Single-message and string
        prompts, the common one-shot shapes, are fully covered.
        """
        if self._has_bidirectional_needs():
            logger.debug(
                "Waiting for the run to end before closing stdin "
                f"(sdk_mcp_servers={len(self.sdk_mcp_servers)}, "
                f"has_hooks={bool(self.hooks)}, "
                f"has_can_use_tool={self.can_use_tool is not None})"
            )
            await self._run_ended_event.wait()

        self._run_final = True
        self._clear_run_end_ceiling()
        await self.transport.end_input()

    async def stream_input(self, stream: AsyncIterable[dict[str, Any]]) -> None:
        """Stream input messages to transport.

        If SDK MCP servers, hooks, or a ``can_use_tool`` callback are present,
        waits for the run to end before closing stdin to allow
        bidirectional control protocol communication. Each prompt written
        owes a run of its own, so the wait is for the last prompt's run, not
        an earlier one's. With no prompt written, it waits only if the CLI
        reports a run under way, such as a deferred tool call it reruns on a
        resume.
        """
        written = 0
        try:
            async for message in stream:
                if self._closed:
                    break
                # First, so that a prompt that can't be encoded leaves the run as it is.
                line = (
                    json.dumps(
                        self.track_prompt(
                            stamp_user_message(message, self._verbatim_prompts)
                        )
                    )
                    + "\n"
                )
                # This prompt owes a run of its own, result included: an
                # earlier one having ended does not end it.
                self._reopen_run()
                self._result_received = False
                self._clear_run_end_ceiling()
                await self.transport.write(line)
                written += 1
        except Exception as e:
            # A user-supplied prompt iterable (or the write) failed. Don't
            # leave stdin open — the CLI would wait for input forever and the
            # consumer's `async for` would never finish — fall through and
            # close it like a normal end of input.
            logger.error("Prompt stream failed; closing stdin: %s", e)
        try:
            if written or self._cli_has_run_under_way():
                self._waits_without_prompt = not written
                await self.wait_for_result_and_end_input()
            else:
                # No prompt was written and the CLI reports no run, so nothing
                # will end a wait. Close stdin now.
                self._run_final = True
                await self.transport.end_input()
        except Exception as e:
            logger.debug(f"Error closing input stream: {e}")

    async def receive_messages(self) -> AsyncIterator[dict[str, Any]]:
        """Receive SDK messages (not control messages).

        ``sdk_host_only`` frames are left out (see ``is_host_only_frame``).
        """
        while (message := await self.receive_frame()) is not None:
            if not is_host_only_frame(message):
                yield message

    async def receive_frame(
        self,
        deadline: float | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> dict[str, Any] | None:
        """Take the next SDK message off the stream, ``sdk_host_only`` included.

        Returns ``None`` at the end of the stream, once ``deadline`` (an
        ``anyio.current_time()`` value) passes with nothing to read (frames
        already buffered are returned even past it), or as soon as ``stop()``
        is true, before taking another frame. Raises the reader's error.
        With ``read_until_idle``, keeps ``consumed_session_state`` and the
        prompt accounting current.
        """
        try:
            if deadline is None and stop is None:
                message = await self._message_receive.receive()
            else:
                received = await self._receive_before(
                    math.inf if deadline is None else deadline, stop
                )
                if received is None:
                    return None
                message = received
        except (anyio.EndOfStream, anyio.ClosedResourceError):
            # ClosedResourceError: disconnect() was called, by the code reading
            # the messages or while it waited. Either way the stream is over.
            return None

        if message.get("type") == "end":
            return None
        if message.get("type") == "error":
            exc = message.get("exception")
            if isinstance(exc, Exception):
                raise exc
            raise Exception(message.get("error", "Unknown error"))
        if not self.read_until_idle:
            return message
        if is_session_state_frame(message):
            state = message.get("state")
            self.consumed_session_state = state if isinstance(state, str) else None
            if state == "idle":
                self._drop_finished_prompts()
            if (
                state == "idle"
                and not self._results_list_prompts
                and self.prompts_written == self._written_at_last_answer
            ):
                # A CLI whose results name no prompts: it is idle, and no
                # prompt was written after the last answered result was read,
                # so take every earlier prompt as answered. (Once results
                # list their prompts, only the lists count: an idle read late
                # can predate a prompt written before the last answer.)
                self._pending_prompts.clear()
        elif message.get("type") == "result":
            self.interrupted = False
            self._account_result(message)
        elif message.get("type") == "command_lifecycle":
            self._note_finished_prompt(message)
        return message

    async def _receive_before(
        self, deadline: float, stop: Callable[[], bool] | None
    ) -> dict[str, Any] | None:
        """``receive()`` that gives up at ``deadline`` or on ``stop()``.

        Waits on ``_message_arrived`` rather than cancelling a ``receive()``:
        anyio drops an item handed to a receiver that is cancelled before it
        resumes, which would lose the frame that arrived as the deadline hit.
        """
        await checkpoint()
        while True:
            if stop is not None and stop():
                return None
            arrived = self._message_arrived
            try:
                return self._message_receive.receive_nowait()
            except anyio.WouldBlock:
                pass
            with anyio.CancelScope(deadline=deadline) as scope:
                await arrived.wait()
            if scope.cancelled_caught:
                return None

    async def close(self) -> None:
        """Close the query and transport.

        Shielded: this runs on the cancellation path (``__aexit__`` after a
        cancelled task), and an unshielded await here would abort before
        ``transport.close()`` ever ran, leaking the CLI subprocess.

        Unlike ``transport.close()``'s shield, this one is not bounded, and it
        covers three awaits that can reach user-supplied code:

        - The final mirror flush below, which reaches a user-supplied
          ``SessionStore``. That flush was already shielded on its own before
          this scope existed, so nothing here makes it worse.
        - Stopping the in-process MCP servers, which cancels any tool call
          still running. ``SdkMcpBridge`` bounds that wait itself: a tool
          that does not react to cancellation (one blocked in a worker
          thread, say) is given up on after a grace period of a few seconds
          per server.
        - ``transport.close()``. For a custom ``Transport`` (accepted by
          ``query(transport=...)`` and ``ClaudeSDKClient(transport=...)``) that
          is arbitrary user code, and an enclosing anyio cancel scope can no
          longer interrupt it: a custom ``close()`` that never returns hangs
          ``disconnect()``.
          ``Transport.close()`` documents the resulting contract —
          implementations must bound their own awaits. Bounding it here instead
          would only abandon a wedged transport half-closed, which is the very
          leak this shield exists to prevent, so the obligation belongs on the
          implementation.

        The SDK's own ``SubprocessCLITransport.close()`` bounds every await
        (~20s worst case).
        """
        with anyio.CancelScope(shield=True):
            await self._close_impl()

    async def _close_impl(self) -> None:
        self._closed = True
        # Final-flush mirror entries before tearing down so .return()/break
        # don't drop the current turn when the process exits immediately.
        if self._transcript_mirror_batcher is not None:
            await self._transcript_mirror_batcher.close()
        for task in list(self._child_tasks):
            task.cancel()
        for bridge in self._sdk_mcp_bridges.values():
            await bridge.aclose()
        if self._read_task is not None and not self._read_task.done():
            self._read_task.cancel()
            await self._read_task.wait()
        self._read_task = None
        # The read task's finally closed the send side; repeat here for the
        # case where start() was never called. Do NOT close the receive
        # side — it belongs to the consumer, and anyio's receive_nowait()
        # checks _closed before the buffer, so closing it here would make a
        # non-parked consumer drop buffered messages with
        # ClosedResourceError. _message_send.close() alone yields
        # EndOfStream after the buffer drains; the consumer calls
        # close_receive_stream() once it's done iterating (#859).
        self._message_send.close()
        await self.transport.close()

    def close_receive_stream(self) -> None:
        """Close the receive side of the message stream.

        Call once the consumer has finished iterating ``receive_messages()``.
        ``close()`` leaves this open so a still-draining consumer can read
        buffered messages; the consumer is responsible for closing it to
        avoid a ``ResourceWarning`` from anyio's ``__del__``.
        """
        self._message_receive.close()

    # Make Query an async iterator
    def __aiter__(self) -> AsyncIterator[dict[str, Any]]:
        """Return async iterator for messages."""
        return self.receive_messages()

    async def __anext__(self) -> dict[str, Any]:
        """Get next message."""
        async for message in self.receive_messages():
            return message
        raise StopAsyncIteration
