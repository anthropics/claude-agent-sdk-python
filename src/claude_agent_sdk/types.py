"""Type definitions for Claude SDK."""

import sys
import warnings
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, TypeAlias

if sys.version_info >= (3, 11):
    from typing import NotRequired, Required, TypedDict
else:
    # PEP 655: stdlib TypedDict on 3.10 doesn't process NotRequired/Required,
    # so __required_keys__ would be wrong. typing_extensions backports the
    # correct behavior.
    from typing_extensions import NotRequired, Required, TypedDict

if TYPE_CHECKING:
    from mcp.server import Server as McpServer
else:
    # Runtime placeholder for forward reference resolution in Pydantic 2.12+
    McpServer = Any

# Permission modes
PermissionMode = Literal[
    "default", "acceptEdits", "plan", "bypassPermissions", "dontAsk", "auto"
]

# SDK Beta features - see https://docs.anthropic.com/en/api/beta-headers
SdkBeta = Literal["context-1m-2025-08-07"]

# Agent definitions
SettingSource = Literal["user", "project", "local"]

# The ClaudeAgentOptions.skills value meaning "every discovered skill".
_SKILLS_ALL: Final = "all"
EffortLevel: TypeAlias = Literal["low", "medium", "high", "xhigh", "max"]


class SystemPromptPreset(TypedDict):
    """System prompt preset configuration."""

    type: Literal["preset"]
    preset: Literal["claude_code"]
    append: NotRequired[str]
    exclude_dynamic_sections: NotRequired[bool]
    """Strip per-user dynamic sections (working directory, auto-memory, git
    status) from the system prompt so it stays static and cacheable across
    users. The stripped content is re-injected into the first user message
    so the model still has access to it.

    Use this when many users share the same preset system prompt and you
    want the prompt-caching prefix to hit cross-user.

    Requires a Claude Code CLI version that supports this option; older
    CLIs silently ignore it.
    """
    snapshot: NotRequired[bool]
    """Whether the session keeps the system prompt it recorded on its first
    request. When True, every later request, including after resume, sends
    the recorded prompt, so changing `append` has no effect until the session
    is compacted or you start a new session. When False, the prompt is rebuilt
    on every request, for example while you iterate on `append` text across
    calls that resume the same session. When omitted, it acts as True, except
    in bare mode (`--bare`), where it acts as False.

    Requires Claude Code CLI 2.1.257 or later. Before 2.1.265, a session with
    an `append` or custom prompt recorded it only when `snapshot` was True.
    """


class SystemPromptCustom(TypedDict):
    """A custom system prompt, in the form that can also set `snapshot`."""

    type: Literal["custom"]
    prompt: str
    snapshot: NotRequired[bool]
    """Same as `SystemPromptPreset.snapshot`, applied to `prompt`."""


class SystemPromptFile(TypedDict):
    """System prompt file configuration."""

    type: Literal["file"]
    path: str


class TaskBudget(TypedDict):
    """API-side task budget in tokens.

    When set, the model is made aware of its remaining token budget so it can
    pace tool use and wrap up before the limit. Sent as
    ``output_config.task_budget`` with the ``task-budgets-2026-03-13`` beta
    header.
    """

    total: int


class ToolsPreset(TypedDict):
    """Tools preset configuration."""

    type: Literal["preset"]
    preset: Literal["claude_code"]


@dataclass
class AgentDefinition:
    """Agent definition configuration."""

    description: str
    prompt: str
    # Deprecated: passing "Skill" here is deprecated; use `skills` instead.
    tools: list[str] | None = None
    disallowedTools: list[str] | None = None  # noqa: N815
    # Model alias ("sonnet", "opus", "haiku", "inherit") or a full model ID.
    model: str | None = None
    skills: list[str] | None = None
    memory: Literal["user", "project", "local"] | None = None
    # Each entry is a server name (str) or an inline {name: config} dict.
    mcpServers: list[str | dict[str, Any]] | None = None  # noqa: N815
    initialPrompt: str | None = None  # noqa: N815
    maxTurns: int | None = None  # noqa: N815
    background: bool | None = None
    effort: EffortLevel | int | None = None
    permissionMode: PermissionMode | None = None  # noqa: N815


# Permission Update types (matching TypeScript SDK)
PermissionUpdateDestination = Literal[
    "userSettings", "projectSettings", "localSettings", "session"
]

PermissionBehavior = Literal["allow", "deny", "ask"]


@dataclass
class PermissionRuleValue:
    """Permission rule value."""

    tool_name: str
    rule_content: str | None = None
    """What the rule matches within the tool, e.g. ``"npm test"`` for Bash.
    ``None`` (or an empty string) makes a rule that covers every use of the tool."""


@dataclass
class PermissionUpdate:
    """Permission update configuration."""

    type: Literal[
        "addRules",
        "replaceRules",
        "removeRules",
        "setMode",
        "addDirectories",
        "removeDirectories",
    ]
    rules: list[PermissionRuleValue] | None = None
    behavior: PermissionBehavior | None = None
    mode: PermissionMode | None = None
    directories: list[str] | None = None
    destination: PermissionUpdateDestination | None = None
    """Where the update applies and is kept: ``"session"`` (in memory until
    the session ends), ``"localSettings"``, ``"projectSettings"`` or
    ``"userSettings"``. ``None`` is sent as ``"session"``."""

    def to_dict(self) -> dict[str, Any]:
        """Convert PermissionUpdate to the control protocol dict format.

        Claude Code rejects an update that lacks a field its type needs, or
        whose ``ruleContent`` is ``null``, and then ignores every update in
        the same response. So this method:

        - leaves ``ruleContent`` out when ``rule_content`` is ``None``, which
          is how Claude Code expects a rule for the whole tool;
        - sends ``"session"`` when ``destination`` is ``None``, so the update
          changes only the current session;
        - raises ``ValueError`` when a field the type needs is ``None``:
          ``rules`` and ``behavior`` for ``addRules``, ``replaceRules`` and
          ``removeRules``, ``mode`` for ``setMode``, and ``directories`` for
          ``addDirectories`` and ``removeDirectories``;
        - raises ``ValueError`` when ``type`` is none of those six.
        """
        result: dict[str, Any] = {
            "type": self.type,
            "destination": self.destination or "session",
        }

        if self.type in ("addRules", "replaceRules", "removeRules"):
            if self.rules is None:
                raise ValueError(
                    f"PermissionUpdate(type={self.type!r}) has no rules. "
                    "Set rules to a list of PermissionRuleValue."
                )
            if self.behavior is None:
                raise ValueError(
                    f"PermissionUpdate(type={self.type!r}) has no behavior. "
                    "Set behavior to 'allow', 'deny' or 'ask'."
                )
            rules: list[dict[str, Any]] = []
            for rule in self.rules:
                wire_rule: dict[str, Any] = {"toolName": rule.tool_name}
                if rule.rule_content is not None:
                    wire_rule["ruleContent"] = rule.rule_content
                rules.append(wire_rule)
            result["rules"] = rules
            result["behavior"] = self.behavior

        elif self.type == "setMode":
            if self.mode is None:
                raise ValueError(
                    "PermissionUpdate(type='setMode') has no mode. "
                    "Set mode to a permission mode such as 'acceptEdits'."
                )
            result["mode"] = self.mode

        elif self.type in ("addDirectories", "removeDirectories"):
            if self.directories is None:
                raise ValueError(
                    f"PermissionUpdate(type={self.type!r}) has no directories. "
                    "Set directories to a list of paths."
                )
            result["directories"] = self.directories

        else:
            raise ValueError(
                f"PermissionUpdate has type {self.type!r}, which this version "
                "of the SDK cannot send. Use one of addRules, replaceRules, "
                "removeRules, setMode, addDirectories or removeDirectories, or "
                "upgrade the SDK if this update came from Claude Code."
            )

        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PermissionUpdate":
        """Construct a PermissionUpdate from the control protocol dict format (inverse of to_dict)."""
        rules = None
        if data.get("rules") is not None:
            rules = [
                PermissionRuleValue(
                    tool_name=r["toolName"],
                    rule_content=r.get("ruleContent"),
                )
                for r in data["rules"]
            ]
        return cls(
            type=data["type"],
            rules=rules,
            behavior=data.get("behavior"),
            mode=data.get("mode"),
            directories=data.get("directories"),
            destination=data.get("destination"),
        )


# Tool callback types
@dataclass
class ToolPermissionContext:
    """Context information for tool permission callbacks."""

    signal: Any | None = None  # Future: abort signal support
    suggestions: list[PermissionUpdate] = field(
        default_factory=list
    )  # Permission suggestions from CLI
    tool_use_id: str | None = None
    """Unique identifier for this specific tool call within the assistant message.
    Multiple tool calls in the same assistant message will have different tool_use_ids.

    Always a non-empty string when delivered to a ``can_use_tool`` callback (the
    wire protocol guarantees it); the ``Optional`` is only for dataclass
    field-ordering compatibility, so callers do not need to handle ``None``."""
    agent_id: str | None = None
    """If running within the context of a sub-agent, the sub-agent's ID."""
    blocked_path: str | None = None
    """The file path that triggered the permission request, if applicable.
    For example, when a Bash command tries to access a path outside allowed directories."""
    decision_reason: str | None = None
    """Explains why this permission request was triggered.
    When a PreToolUse hook returns ``permissionDecision: "ask"`` with a
    ``permissionDecisionReason``, that reason is forwarded here."""
    title: str | None = None
    """Full permission prompt sentence (e.g. "Claude wants to read foo.txt").
    Use this as the primary prompt text when present instead of reconstructing
    from tool name + input."""
    display_name: str | None = None
    """Short noun phrase for the tool action (e.g. "Read file"), suitable for
    button labels or compact UI."""
    description: str | None = None
    """Human-readable subtitle for the permission UI."""
    auto_mode_unchecked: bool = False
    """Auto mode's safety check did not run for this call. Show it to a person.
    ``decision_reason`` has the sentence to show. It can be the tool's own reason
    for asking, so also say that nothing checked the call.

    An allow covers this call only, so the CLI drops any ``updated_permissions``
    returned with it. See
    :attr:`ClaudeAgentOptions.ask_when_auto_mode_cannot_check`."""


# Match TypeScript's PermissionResult structure
@dataclass
class PermissionResultAllow:
    """Allow permission result."""

    behavior: Literal["allow"] = "allow"
    updated_input: dict[str, Any] | None = None
    updated_permissions: list[PermissionUpdate] | None = None
    """Permission updates to apply along with this allow. If any of them cannot
    be sent (``PermissionUpdate.to_dict`` raises ``ValueError``), none are
    sent and a warning is logged; the tool call is still allowed."""


@dataclass
class PermissionResultDeny:
    """Deny permission result."""

    behavior: Literal["deny"] = "deny"
    message: str = ""
    """Why the call was denied. If blank, the SDK sends a sentence naming the tool."""
    interrupt: bool = False


PermissionResult = PermissionResultAllow | PermissionResultDeny

CanUseTool = Callable[
    [str, dict[str, Any], ToolPermissionContext], Awaitable[PermissionResult]
]


##### Hook types
# Mirrors HOOK_EVENTS in the TypeScript SDK; keep in sync.
HookEvent = (
    Literal["PreToolUse"]
    | Literal["PostToolUse"]
    | Literal["PostToolUseFailure"]
    | Literal["UserPromptSubmit"]
    | Literal["Stop"]
    | Literal["SubagentStop"]
    | Literal["PreCompact"]
    | Literal["Notification"]
    | Literal["SubagentStart"]
    | Literal["PermissionRequest"]
    | Literal["PostToolBatch"]
    | Literal["UserPromptExpansion"]
    | Literal["SessionStart"]
    | Literal["SessionEnd"]
    | Literal["StopFailure"]
    | Literal["PostCompact"]
    | Literal["PreModelSwitch"]
    | Literal["PostModelSwitch"]
    | Literal["PermissionDenied"]
    | Literal["Setup"]
    | Literal["TeammateIdle"]
    | Literal["TaskCreated"]
    | Literal["TaskCompleted"]
    | Literal["Elicitation"]
    | Literal["ElicitationResult"]
    | Literal["ConfigChange"]
    | Literal["WorktreeCreate"]
    | Literal["WorktreeRemove"]
    | Literal["InstructionsLoaded"]
    | Literal["CwdChanged"]
    | Literal["FileChanged"]
    | Literal["DirectoryAdded"]
    | Literal["MessageDisplay"]
    | Literal["Interrupt"]
    | Literal["PreSkillShellCommand"]
)


# Hook input types - strongly typed for each hook event
class HookEffort(TypedDict):
    """Reasoning effort in effect when a hook fires."""

    level: str
    """Effort level for the current turn (e.g. ``"low"``, ``"high"``,
    ``"max"``), after any downgrade for the selected model."""


class BaseHookInput(TypedDict):
    """Base hook input fields present across many hook events."""

    session_id: str
    transcript_path: str
    cwd: str
    permission_mode: NotRequired[str]
    prompt_id: NotRequired[str]
    """UUID of the user prompt being processed. Matches the ``prompt.id``
    attribute on OpenTelemetry events. Absent until the first user input."""
    effort: NotRequired[HookEffort]
    """Effort in effect for the current turn. Present for hooks that fire
    within a tool-use context (PreToolUse, PostToolUse, Stop, SubagentStop,
    etc.) on models that support effort."""


# agent_id/agent_type are present on BaseHookInput in the CLI's schema but are
# declared per-hook here because SubagentStartHookInput/SubagentStopHookInput
# need them as *required*, and PEP 655 forbids narrowing NotRequired->Required
# in a TypedDict subclass. They are declared on the tool-lifecycle types and on
# the other types the CLI is known to populate inside a sub-agent. With --agent,
# further events can carry agent_type at runtime.
class _SubagentContextMixin(TypedDict, total=False):
    """Optional sub-agent attribution fields for tool-lifecycle hooks.

    agent_id: Sub-agent identifier. Present only when the hook fires from
    inside a Task-spawned sub-agent; absent on the main thread. Matches the
    agent_id emitted by that sub-agent's SubagentStart/SubagentStop hooks.
    When multiple sub-agents run in parallel their tool-lifecycle hooks
    interleave over the same control channel — this is the only reliable
    way to attribute each one to the correct sub-agent.

    agent_type: Agent type name (e.g. "general-purpose", "code-reviewer").
    Present inside a sub-agent (alongside agent_id), or on the main thread
    of a session started with --agent (without agent_id).
    """

    agent_id: str
    agent_type: str


class PreToolUseHookInput(BaseHookInput, _SubagentContextMixin):
    """Input data for PreToolUse hook events."""

    hook_event_name: Literal["PreToolUse"]
    tool_name: str
    tool_input: dict[str, Any]
    tool_use_id: str


class PostToolUseHookInput(BaseHookInput, _SubagentContextMixin):
    """Input data for PostToolUse hook events."""

    hook_event_name: Literal["PostToolUse"]
    tool_name: str
    tool_input: dict[str, Any]
    tool_response: Any
    tool_use_id: str
    duration_ms: NotRequired[int]
    """Tool execution time in milliseconds. Excludes permission-prompt and
    hook time."""


class PostToolUseFailureHookInput(BaseHookInput, _SubagentContextMixin):
    """Input data for PostToolUseFailure hook events."""

    hook_event_name: Literal["PostToolUseFailure"]
    tool_name: str
    tool_input: dict[str, Any]
    tool_use_id: str
    error: str
    is_interrupt: NotRequired[bool]
    duration_ms: NotRequired[int]
    """Tool execution time in milliseconds. Excludes permission-prompt and
    hook time."""


class UserPromptSubmitHookInput(BaseHookInput):
    """Input data for UserPromptSubmit hook events."""

    hook_event_name: Literal["UserPromptSubmit"]
    prompt: str


class BackgroundTaskSummary(TypedDict):
    """In-flight background task, as listed on Stop and SubagentStop inputs.

    ``description`` and ``command`` are capped at 1000 characters; a clipped
    value ends with an in-string ``"… [+N chars]"`` marker, so it is not
    always the original text.
    """

    id: str
    type: str
    """Task-type label (e.g. ``"shell"``, ``"subagent"``, ``"monitor"``,
    ``"workflow"``). Falls back to the raw discriminant for unknown types."""
    status: str
    description: str
    command: NotRequired[str]
    """Shell command line. Only present for ``shell`` tasks."""
    agent_type: NotRequired[str]
    """Subagent type name. Only present for ``subagent`` tasks."""
    server: NotRequired[str]
    """MCP server name. Only present for ``monitor`` / MCP tasks."""
    tool: NotRequired[str]
    """MCP tool name. Only present for ``monitor`` / MCP tasks."""
    name: NotRequired[str]
    """Workflow name. Only present for ``workflow`` tasks."""


class SessionCronSummary(TypedDict):
    """Session-scoped scheduled wakeup, as listed on Stop and SubagentStop inputs."""

    id: str
    schedule: str
    """Cron expression, e.g. ``"0 9 * * 1-5"``."""
    recurring: bool
    """False for one-shot wakeups; True for tasks that re-fire on every match."""
    prompt: str
    """Prompt submitted when the cron fires. Capped at 1000 characters; a
    clipped value ends with an in-string ``"… [+N chars]"`` marker."""


class StopHookInput(BaseHookInput):
    """Input data for Stop hook events."""

    hook_event_name: Literal["Stop"]
    stop_hook_active: bool
    last_assistant_message: NotRequired[str]
    """Text content of the last assistant message before stopping."""
    background_tasks: NotRequired[list[BackgroundTaskSummary]]
    """In-flight background work in this session. Empty when nothing is in
    flight."""
    session_crons: NotRequired[list[SessionCronSummary]]
    """Session-scoped scheduled wakeups that will resume this session later.
    Empty when none are scheduled."""


class SubagentStopHookInput(BaseHookInput):
    """Input data for SubagentStop hook events."""

    hook_event_name: Literal["SubagentStop"]
    stop_hook_active: bool
    agent_id: str
    agent_transcript_path: str
    agent_type: str
    last_assistant_message: NotRequired[str]
    """Text content of the subagent's last assistant message before stopping."""
    background_tasks: NotRequired[list[BackgroundTaskSummary]]
    """In-flight background work, scoped to the parent session."""
    session_crons: NotRequired[list[SessionCronSummary]]
    """Scheduled wakeups, scoped to the parent session."""


class PreCompactHookInput(BaseHookInput):
    """Input data for PreCompact hook events."""

    hook_event_name: Literal["PreCompact"]
    trigger: Literal["manual", "auto"]
    custom_instructions: str | None


class NotificationHookInput(BaseHookInput):
    """Input data for Notification hook events."""

    hook_event_name: Literal["Notification"]
    message: str
    title: NotRequired[str]
    notification_type: str


class SubagentStartHookInput(BaseHookInput):
    """Input data for SubagentStart hook events."""

    hook_event_name: Literal["SubagentStart"]
    agent_id: str
    agent_type: str


class PermissionRequestHookInput(BaseHookInput, _SubagentContextMixin):
    """Input data for PermissionRequest hook events."""

    hook_event_name: Literal["PermissionRequest"]
    tool_name: str
    tool_input: dict[str, Any]
    permission_suggestions: NotRequired[list[Any]]


class PostToolBatchToolCall(TypedDict):
    """One tool call in a PostToolBatch hook's ``tool_calls``."""

    tool_name: str
    tool_input: dict[str, Any]
    tool_use_id: str
    tool_response: NotRequired[Any]
    """The tool result as sent to the model, e.g. a string for Bash and Read.

    This can differ from ``PostToolUseHookInput.tool_response`` for the same
    call, which carries the tool's structured output.
    """


class PostToolBatchHookInput(BaseHookInput, _SubagentContextMixin):
    """Input data for PostToolBatch hook events."""

    hook_event_name: Literal["PostToolBatch"]
    tool_calls: list[PostToolBatchToolCall]


class UserPromptExpansionHookInput(BaseHookInput):
    """Input data for UserPromptExpansion hook events."""

    hook_event_name: Literal["UserPromptExpansion"]
    expansion_type: Literal["slash_command", "mcp_prompt"]
    command_name: str
    command_args: str
    command_source: NotRequired[str]
    prompt: str


class SessionStartHookInput(BaseHookInput):
    """Input data for SessionStart hook events.

    As of CLI 2.1.358, SessionStart events fired while the CLI process starts
    (``source`` of ``"startup"``, ``"resume"`` or ``"fork"``) run before the
    SDK registers its hook callbacks, so SDK callbacks do not receive them.
    Callbacks do receive SessionStart events fired later in the session, such
    as ``source="compact"``. To run code at startup, run it before connecting.
    """

    hook_event_name: Literal["SessionStart"]
    source: Literal["startup", "resume", "clear", "compact", "fork"]
    agent_type: NotRequired[str]
    model: NotRequired[str]
    session_title: NotRequired[str]
    seconds_since_last_response: NotRequired[float]
    context_tokens: NotRequired[int]
    prompt_cache_likely_expired: NotRequired[bool]
    estimated_cache_write_usd: NotRequired[float]


class SessionEndHookInput(BaseHookInput):
    """Input data for SessionEnd hook events.

    As of CLI 2.1.358, SDK callbacks receive this event when ``/clear`` ends a
    session, but not when the CLI process exits. To run code at exit, run it
    after disconnecting.
    """

    hook_event_name: Literal["SessionEnd"]
    reason: Literal["clear", "resume", "logout", "prompt_input_exit", "other"]


class StopFailureHookInput(BaseHookInput, _SubagentContextMixin):
    """Input data for StopFailure hook events."""

    hook_event_name: Literal["StopFailure"]
    error: str
    """Error category, e.g. ``"rate_limit"`` or ``"overloaded"``."""
    error_details: NotRequired[str]
    last_assistant_message: NotRequired[str]


class PostCompactHookInput(BaseHookInput):
    """Input data for PostCompact hook events."""

    hook_event_name: Literal["PostCompact"]
    trigger: Literal["manual", "auto"]
    compact_summary: str


class PreModelSwitchHookInput(BaseHookInput):
    """Input data for PreModelSwitch hook events."""

    hook_event_name: Literal["PreModelSwitch"]
    from_model: str
    to_model: str
    requested_model: str | None
    source: Literal["command", "picker", "sdk"]
    context_tokens: int
    prompt_cache_warm: bool
    cache_ttl: Literal["5m", "1h"]
    estimated_cache_write_usd: float
    pricing: Literal["configured", "catalog", "default"]


class PostModelSwitchHookInput(BaseHookInput):
    """Input data for PostModelSwitch hook events."""

    hook_event_name: Literal["PostModelSwitch"]
    from_model: str
    to_model: str
    requested_model: str | None
    source: Literal["command", "picker", "sdk", "auto", "resume"]
    context_tokens: int
    prompt_cache_warm: bool
    cache_ttl: Literal["5m", "1h"]
    estimated_cache_write_usd: float
    pricing: Literal["configured", "catalog", "default"]


class PermissionDeniedHookInput(BaseHookInput, _SubagentContextMixin):
    """Input data for PermissionDenied hook events."""

    hook_event_name: Literal["PermissionDenied"]
    tool_name: str
    tool_input: dict[str, Any]
    tool_use_id: str
    reason: str
    mcp_server: NotRequired[dict[str, Any]]
    """The MCP server serving the tool, as ``{"name": ..., "source": ...}``."""


class SetupHookInput(BaseHookInput):
    """Input data for Setup hook events.

    As of CLI 2.1.358, Setup runs before the SDK registers its hook callbacks,
    so SDK callbacks do not receive it.
    """

    hook_event_name: Literal["Setup"]
    trigger: Literal["init", "maintenance"]


class TeammateIdleHookInput(BaseHookInput):
    """Input data for TeammateIdle hook events."""

    hook_event_name: Literal["TeammateIdle"]
    teammate_name: str
    team_name: str


class TaskCreatedHookInput(BaseHookInput, _SubagentContextMixin):
    """Input data for TaskCreated hook events."""

    hook_event_name: Literal["TaskCreated"]
    task_id: str
    task_subject: str
    task_description: NotRequired[str]
    teammate_name: NotRequired[str]
    team_name: NotRequired[str]


class TaskCompletedHookInput(BaseHookInput, _SubagentContextMixin):
    """Input data for TaskCompleted hook events."""

    hook_event_name: Literal["TaskCompleted"]
    task_id: str
    task_subject: str
    task_description: NotRequired[str]
    teammate_name: NotRequired[str]
    team_name: NotRequired[str]


class ElicitationHookInput(BaseHookInput):
    """Input data for Elicitation hook events."""

    hook_event_name: Literal["Elicitation"]
    mcp_server_name: str
    message: str
    mode: NotRequired[Literal["form", "url"]]
    url: NotRequired[str]
    elicitation_id: NotRequired[str]
    requested_schema: NotRequired[dict[str, Any]]


class ElicitationResultHookInput(BaseHookInput):
    """Input data for ElicitationResult hook events."""

    hook_event_name: Literal["ElicitationResult"]
    mcp_server_name: str
    elicitation_id: NotRequired[str]
    mode: NotRequired[Literal["form", "url"]]
    action: Literal["accept", "decline", "cancel"]
    content: NotRequired[dict[str, Any]]


class ConfigChangeHookInput(BaseHookInput):
    """Input data for ConfigChange hook events."""

    hook_event_name: Literal["ConfigChange"]
    source: Literal[
        "user_settings",
        "project_settings",
        "local_settings",
        "policy_settings",
        "skills",
    ]
    file_path: NotRequired[str]


class WorktreeCreateHookInput(BaseHookInput):
    """Input data for WorktreeCreate hook events."""

    hook_event_name: Literal["WorktreeCreate"]
    name: str


class WorktreeRemoveHookInput(BaseHookInput):
    """Input data for WorktreeRemove hook events."""

    hook_event_name: Literal["WorktreeRemove"]
    worktree_path: str


class InstructionsLoadedHookInput(BaseHookInput, _SubagentContextMixin):
    """Input data for InstructionsLoaded hook events."""

    hook_event_name: Literal["InstructionsLoaded"]
    file_path: str
    memory_type: Literal["User", "Project", "Local", "Managed"]
    load_reason: Literal[
        "session_start", "nested_traversal", "path_glob_match", "include", "compact"
    ]
    globs: NotRequired[list[str]]
    trigger_file_path: NotRequired[str]
    parent_file_path: NotRequired[str]


class CwdChangedHookInput(BaseHookInput):
    """Input data for CwdChanged hook events."""

    hook_event_name: Literal["CwdChanged"]
    old_cwd: str
    new_cwd: str


class FileChangedHookInput(BaseHookInput):
    """Input data for FileChanged hook events."""

    hook_event_name: Literal["FileChanged"]
    file_path: str
    event: Literal["change", "add", "unlink"]


class DirectoryAddedHookInput(BaseHookInput):
    """Input data for DirectoryAdded hook events."""

    hook_event_name: Literal["DirectoryAdded"]
    directory: str
    source: Literal["slash_command", "register_repo_root"]


class MessageDisplayHookInput(BaseHookInput):
    """Input data for MessageDisplay hook events."""

    hook_event_name: Literal["MessageDisplay"]
    turn_id: str
    message_id: str
    index: int
    final: bool
    delta: str


class InterruptHookInput(BaseHookInput):
    """Input data for Interrupt hook events.

    Fires when an interrupt ends the main conversation's turn. The CLI ignores
    the hook's output.
    """

    hook_event_name: Literal["Interrupt"]
    source: Literal["user", "session", "system"]
    """Who stopped the turn. ``ClaudeSDKClient.interrupt()`` reports ``"user"``."""
    reason: Literal["stop", "permission_denied", "rewind", "other"]
    via: NotRequired[Literal["terminal", "client"]]


class PreSkillShellCommandHookInput(BaseHookInput, _SubagentContextMixin):
    """Input data for PreSkillShellCommand hook events.

    Fires before a shell command embedded in a skill or slash command runs.
    """

    hook_event_name: Literal["PreSkillShellCommand"]
    tool_name: str
    tool_input: dict[str, Any]
    tool_use_id: str
    """Identifies this command. It doesn't match a tool call in the transcript."""
    command_name: str
    command_source: NotRequired[str]
    invoked_by: Literal["user", "claude", "other"]


# Union type for all hook inputs
HookInput = (
    PreToolUseHookInput
    | PostToolUseHookInput
    | PostToolUseFailureHookInput
    | UserPromptSubmitHookInput
    | StopHookInput
    | SubagentStopHookInput
    | PreCompactHookInput
    | NotificationHookInput
    | SubagentStartHookInput
    | PermissionRequestHookInput
    | PostToolBatchHookInput
    | UserPromptExpansionHookInput
    | SessionStartHookInput
    | SessionEndHookInput
    | StopFailureHookInput
    | PostCompactHookInput
    | PreModelSwitchHookInput
    | PostModelSwitchHookInput
    | PermissionDeniedHookInput
    | SetupHookInput
    | TeammateIdleHookInput
    | TaskCreatedHookInput
    | TaskCompletedHookInput
    | ElicitationHookInput
    | ElicitationResultHookInput
    | ConfigChangeHookInput
    | WorktreeCreateHookInput
    | WorktreeRemoveHookInput
    | InstructionsLoadedHookInput
    | CwdChangedHookInput
    | FileChangedHookInput
    | DirectoryAddedHookInput
    | MessageDisplayHookInput
    | InterruptHookInput
    | PreSkillShellCommandHookInput
)


# Hook-specific output types
class PreToolUseHookSpecificOutput(TypedDict):
    """Hook-specific output for PreToolUse events."""

    hookEventName: Literal["PreToolUse"]
    permissionDecision: NotRequired[Literal["allow", "deny", "ask", "defer"]]
    permissionDecisionReason: NotRequired[str]
    updatedInput: NotRequired[dict[str, Any]]
    additionalContext: NotRequired[str]


class PostToolUseHookSpecificOutput(TypedDict):
    """Hook-specific output for PostToolUse events."""

    hookEventName: Literal["PostToolUse"]
    additionalContext: NotRequired[str]
    updatedToolOutput: NotRequired[Any]
    """Replaces the tool output before it is sent to the model.

    For built-in tools (Bash, Read, Edit, etc.) the value must match the tool's
    output schema (e.g. ``{"stdout": ..., "stderr": ..., "interrupted": ...}``
    for Bash); a mismatched shape is rejected and the original output is kept.
    """
    updatedMCPToolOutput: NotRequired[Any]
    """Replaces the output for MCP tools only. Prefer ``updatedToolOutput``,
    which works for all tools.
    """


class PostToolUseFailureHookSpecificOutput(TypedDict):
    """Hook-specific output for PostToolUseFailure events."""

    hookEventName: Literal["PostToolUseFailure"]
    additionalContext: NotRequired[str]


class UserPromptSubmitHookSpecificOutput(TypedDict):
    """Hook-specific output for UserPromptSubmit events."""

    hookEventName: Literal["UserPromptSubmit"]
    additionalContext: NotRequired[str]
    sessionTitle: NotRequired[str]
    """Sets the session title."""
    suppressOriginalPrompt: NotRequired[bool]
    """When ``decision`` is ``"block"``, omit the original prompt from the
    block message."""


class UserPromptExpansionHookSpecificOutput(TypedDict):
    """Hook-specific output for UserPromptExpansion events."""

    hookEventName: Literal["UserPromptExpansion"]
    additionalContext: NotRequired[str]
    suppressOriginalPrompt: NotRequired[bool]
    """When ``decision`` is ``"block"``, omit the original prompt from the
    block message."""


class SessionStartHookSpecificOutput(TypedDict):
    """Hook-specific output for SessionStart events."""

    hookEventName: Literal["SessionStart"]
    additionalContext: NotRequired[str]
    initialUserMessage: NotRequired[str]
    """Used as the first user message of the session."""
    sessionTitle: NotRequired[str]
    """Sets the session title. Ignored when the session starts from
    ``clear`` or ``compact``."""
    watchPaths: NotRequired[list[str]]
    """Absolute paths to watch for FileChanged events during this session."""
    reloadSkills: NotRequired[bool]
    """Re-scan skill and command directories after SessionStart hooks
    complete, so skills the hook installed are available in the same
    session."""


class NotificationHookSpecificOutput(TypedDict):
    """Hook-specific output for Notification events."""

    hookEventName: Literal["Notification"]
    additionalContext: NotRequired[str]


class SubagentStartHookSpecificOutput(TypedDict):
    """Hook-specific output for SubagentStart events."""

    hookEventName: Literal["SubagentStart"]
    additionalContext: NotRequired[str]


class PermissionRequestHookSpecificOutput(TypedDict):
    """Hook-specific output for PermissionRequest events."""

    hookEventName: Literal["PermissionRequest"]
    decision: dict[str, Any]


class PostToolBatchHookSpecificOutput(TypedDict):
    """Hook-specific output for PostToolBatch events."""

    hookEventName: Literal["PostToolBatch"]
    additionalContext: NotRequired[str]


class StopHookSpecificOutput(TypedDict):
    """Hook-specific output for Stop events.

    ``additionalContext`` is non-error feedback delivered to the model; the
    conversation continues so the model can act on it.
    """

    hookEventName: Literal["Stop"]
    additionalContext: NotRequired[str]


class SubagentStopHookSpecificOutput(TypedDict):
    """Hook-specific output for SubagentStop events.

    ``additionalContext`` is non-error feedback delivered to the subagent; the
    subagent continues so it can act on it.
    """

    hookEventName: Literal["SubagentStop"]
    additionalContext: NotRequired[str]


class PermissionDeniedHookSpecificOutput(TypedDict):
    """Hook-specific output for PermissionDenied events."""

    hookEventName: Literal["PermissionDenied"]
    retry: NotRequired[bool]
    """Tell the model it may retry the denied tool call. Ignored for denials
    without a classifier verdict."""


class PreModelSwitchHookSpecificOutput(TypedDict):
    """Hook-specific output for PreModelSwitch events."""

    hookEventName: Literal["PreModelSwitch"]
    permissionDecision: NotRequired[Literal["allow", "deny", "ask"]]
    """``"allow"`` proceeds, ``"deny"`` cancels the switch. ``"ask"`` is
    treated as a refusal outside an interactive session."""
    permissionDecisionReason: NotRequired[str]


class PostModelSwitchHookSpecificOutput(TypedDict):
    """Hook-specific output for PostModelSwitch events."""

    hookEventName: Literal["PostModelSwitch"]
    additionalContext: NotRequired[str]
    """Reaches the model with the next request the new model serves."""


class ElicitationHookSpecificOutput(TypedDict):
    """Hook-specific output for Elicitation events.

    Return this to accept or decline an MCP elicitation request
    programmatically.
    """

    hookEventName: Literal["Elicitation"]
    action: NotRequired[Literal["accept", "decline", "cancel"]]
    content: NotRequired[dict[str, Any]]
    """Form field values to submit. Only used when ``action`` is
    ``"accept"``."""


class ElicitationResultHookSpecificOutput(TypedDict):
    """Hook-specific output for ElicitationResult events.

    Return this to override the action or content before the response is sent
    to the MCP server.
    """

    hookEventName: Literal["ElicitationResult"]
    action: NotRequired[Literal["accept", "decline", "cancel"]]
    content: NotRequired[dict[str, Any]]


class CwdChangedHookSpecificOutput(TypedDict):
    """Hook-specific output for CwdChanged events."""

    hookEventName: Literal["CwdChanged"]
    watchPaths: NotRequired[list[str]]
    """Absolute paths to watch for FileChanged events. Replaces the current
    dynamic watch list."""


class FileChangedHookSpecificOutput(TypedDict):
    """Hook-specific output for FileChanged events."""

    hookEventName: Literal["FileChanged"]
    watchPaths: NotRequired[list[str]]
    """Absolute paths to watch for FileChanged events. Replaces the current
    dynamic watch list."""


class WorktreeCreateHookSpecificOutput(TypedDict):
    """Hook-specific output for WorktreeCreate events."""

    hookEventName: Literal["WorktreeCreate"]
    worktreePath: str
    """Absolute path to the created worktree directory."""


class MessageDisplayHookSpecificOutput(TypedDict):
    """Hook-specific output for MessageDisplay events.

    Display-only: replaces the text on screen without changing the stored
    message or what the model sees.
    """

    hookEventName: Literal["MessageDisplay"]
    displayContent: NotRequired[str]
    """Text displayed in place of the delta. Omit it to display the
    original."""


HookSpecificOutput = (
    PreToolUseHookSpecificOutput
    | PostToolUseHookSpecificOutput
    | PostToolUseFailureHookSpecificOutput
    | UserPromptSubmitHookSpecificOutput
    | SessionStartHookSpecificOutput
    | NotificationHookSpecificOutput
    | SubagentStartHookSpecificOutput
    | PermissionRequestHookSpecificOutput
    | UserPromptExpansionHookSpecificOutput
    | PostToolBatchHookSpecificOutput
    | StopHookSpecificOutput
    | SubagentStopHookSpecificOutput
    | PermissionDeniedHookSpecificOutput
    | PreModelSwitchHookSpecificOutput
    | PostModelSwitchHookSpecificOutput
    | ElicitationHookSpecificOutput
    | ElicitationResultHookSpecificOutput
    | CwdChangedHookSpecificOutput
    | FileChangedHookSpecificOutput
    | WorktreeCreateHookSpecificOutput
    | MessageDisplayHookSpecificOutput
)


# See https://docs.anthropic.com/en/docs/claude-code/hooks#advanced%3A-json-output
# for documentation of the output types.
#
# IMPORTANT: The Python SDK uses `async_` and `continue_` (with underscores) to avoid
# Python keyword conflicts. These fields are automatically converted to `async` and
# `continue` when sent to the CLI. You should use the underscore versions in your
# Python code.
class AsyncHookJSONOutput(TypedDict):
    """Async hook output that defers hook execution.

    Attributes:
        async_: Set to True to defer hook execution. Note: This is converted to
            "async" when sent to the CLI - use "async_" in your Python code.
        asyncTimeout: Optional timeout in milliseconds for the async operation.
    """

    async_: Literal[
        True
    ]  # Using async_ to avoid Python keyword (converted to "async" for CLI)
    asyncTimeout: NotRequired[int]


class SyncHookJSONOutput(TypedDict):
    """Synchronous hook output with control and decision fields.

    This defines the structure for hook callbacks to control execution and provide
    feedback to Claude.

    Attributes:
        continue_: Whether Claude should proceed after hook execution (default: True).
            Note: This is converted to "continue" when sent to the CLI.
        suppressOutput: Hide stdout from transcript mode (default: False).
        stopReason: Message shown when continue is False.
        decision: Set to "block" to indicate blocking behavior.
        systemMessage: Warning message displayed to the user.
        reason: Feedback message for Claude about the decision.
        hookSpecificOutput: Event-specific controls (e.g., permissionDecision for
            PreToolUse, additionalContext for PostToolUse).

    Note: The CLI documentation shows field names without underscores ("async", "continue"),
    but Python code should use the underscore versions ("async_", "continue_") as they
    are automatically converted.
    """

    # Common control fields
    continue_: NotRequired[
        bool
    ]  # Using continue_ to avoid Python keyword (converted to "continue" for CLI)
    suppressOutput: NotRequired[bool]
    stopReason: NotRequired[str]

    # Decision fields
    # Note: "approve" is deprecated for PreToolUse (use permissionDecision instead)
    # For other hooks, only "block" is meaningful
    decision: NotRequired[Literal["block"]]
    systemMessage: NotRequired[str]
    reason: NotRequired[str]

    # Hook-specific outputs
    hookSpecificOutput: NotRequired[HookSpecificOutput]


HookJSONOutput = AsyncHookJSONOutput | SyncHookJSONOutput


class HookContext(TypedDict):
    """Context information for hook callbacks.

    Attributes:
        signal: Reserved for future abort signal support. Currently always None.
    """

    signal: Any | None  # Future: abort signal support


HookCallback = Callable[
    # HookCallback input parameters:
    # - input: Strongly-typed hook input with discriminated unions based on hook_event_name
    # - tool_use_id: Optional tool use identifier
    # - context: Hook context with abort signal support (currently placeholder)
    [HookInput, str | None, HookContext],
    Awaitable[HookJSONOutput],
]


# Hook matcher configuration
@dataclass
class HookMatcher:
    """Hook matcher configuration."""

    # See https://docs.anthropic.com/en/docs/claude-code/hooks#structure for the
    # expected string value. For example, for PreToolUse, the matcher can be
    # a tool name like "Bash" or a combination of tool names like
    # "Write|MultiEdit|Edit".
    matcher: str | None = None

    # A list of Python functions with function signature HookCallback
    hooks: list[HookCallback] = field(default_factory=list)

    # Timeout in seconds for all hooks in this matcher (default: 60)
    timeout: float | None = None

    # What happens when a callback in this matcher fails. With "block", a
    # callback that raises, returns None (a path with no return), or returns a
    # value the CLI rejects, such as permissionDecision "Deny", blocks the
    # action, so a callback with no opinion must return {}. Unrecognized keys
    # are not a failure. Stop, SubagentStop, TaskCompleted and TeammateIdle
    # ignore this option. A PermissionRequest block counts only if it lands
    # before can_use_tool answers. Unset or "continue" counts a failure as no
    # decision. With "block", connecting to a CLI too old to honor it raises
    # CLIConnectionError.
    on_failure: Literal["continue", "block"] | None = None


# MCP Server config
class McpStdioServerConfig(TypedDict):
    """MCP stdio server configuration."""

    type: NotRequired[Literal["stdio"]]  # Optional for backwards compatibility
    command: str
    args: NotRequired[list[str]]
    env: NotRequired[dict[str, str]]


class McpSSEServerConfig(TypedDict):
    """MCP SSE server configuration."""

    type: Literal["sse"]
    url: str
    headers: NotRequired[dict[str, str]]


class McpHttpServerConfig(TypedDict):
    """MCP HTTP server configuration."""

    type: Literal["http"]
    url: str
    headers: NotRequired[dict[str, str]]


class McpSdkServerConfig(TypedDict):
    """SDK (in-process) MCP server configuration.

    Usually produced by ``create_sdk_mcp_server()``. ``instance`` may also be
    any ``mcp.server.Server`` you have built yourself; the SDK serves it to
    Claude Code over an in-memory MCP transport (one ``Server.run`` per
    query, so its lifespan runs once), and the requests it handles (tools,
    resources, prompts, ...) all reach it. Requests and notifications the
    server sends to the client (sampling, elicitation, roots, logging,
    progress) are not forwarded yet, and on mcp 1.x its tools are not
    cancelled when Claude Code abandons a call: they run to completion.
    """

    type: Literal["sdk"]
    name: str
    instance: "McpServer"


McpServerConfig = (
    McpStdioServerConfig | McpSSEServerConfig | McpHttpServerConfig | McpSdkServerConfig
)


# MCP Server Status types (returned by get_mcp_status)
# These mirror the TypeScript SDK's McpServerStatus type and use wire-format
# field names (camelCase where applicable) since they come directly from CLI
# JSON output.


class McpSdkServerConfigStatus(TypedDict):
    """SDK MCP server config as returned in status responses.

    Unlike McpSdkServerConfig (which includes the in-process `instance`),
    this output-only type only has serializable fields.
    """

    type: Literal["sdk"]
    name: str


class McpClaudeAIProxyServerConfig(TypedDict):
    """Claude.ai proxy MCP server config.

    Output-only type that appears in status responses for servers proxied
    through Claude.ai.
    """

    type: Literal["claudeai-proxy"]
    url: str
    id: str


# Broader config type for status responses (includes claudeai-proxy which is
# output-only)
McpServerStatusConfig = (
    McpStdioServerConfig
    | McpSSEServerConfig
    | McpHttpServerConfig
    | McpSdkServerConfigStatus
    | McpClaudeAIProxyServerConfig
)


class McpToolAnnotations(TypedDict, total=False):
    """Tool annotations as returned in MCP server status.

    Wire format uses camelCase field names (from CLI JSON output).
    """

    readOnly: bool
    destructive: bool
    openWorld: bool


class McpToolInfo(TypedDict):
    """Information about a tool provided by an MCP server."""

    name: str
    description: NotRequired[str]
    annotations: NotRequired[McpToolAnnotations]


class McpServerInfo(TypedDict):
    """Server info from MCP initialize handshake (available when connected)."""

    name: str
    version: str


# Connection status values for an MCP server
McpServerConnectionStatus = Literal[
    "connected", "failed", "needs-auth", "pending", "disabled"
]


class McpServerStatus(TypedDict):
    """Status information for an MCP server connection.

    Returned by `ClaudeSDKClient.get_mcp_status()` in the `mcpServers` list.
    """

    name: str
    """Server name as configured."""

    status: McpServerConnectionStatus
    """Current connection status."""

    serverInfo: NotRequired[McpServerInfo]
    """Server information from MCP handshake (available when connected)."""

    error: NotRequired[str]
    """Error message (available when status is 'failed')."""

    config: NotRequired[McpServerStatusConfig]
    """Server configuration (includes URL for HTTP/SSE servers)."""

    scope: NotRequired[str]
    """Configuration scope (e.g., project, user, local, claudeai, managed)."""

    tools: NotRequired[list[McpToolInfo]]
    """Tools provided by this server (available when connected)."""


class McpStatusResponse(TypedDict):
    """Response from `ClaudeSDKClient.get_mcp_status()`.

    Wraps the list of server statuses under the `mcpServers` key, matching
    the wire-format response shape.
    """

    mcpServers: list[McpServerStatus]


class ContextUsageCategory(TypedDict):
    """A single context usage category (system prompt, tools, messages, etc.)."""

    name: str
    tokens: int
    color: str
    isDeferred: NotRequired[bool]


class ContextUsageResponse(TypedDict):
    """Response from `ClaudeSDKClient.get_context_usage()`.

    Provides a breakdown of current context window usage by category,
    matching the data shown by the `/context` command in the CLI.
    """

    categories: list[ContextUsageCategory]
    """Token usage broken down by category (system prompt, tools, messages, etc.)."""

    totalTokens: int
    """Total tokens currently in the context window."""

    maxTokens: int
    """Effective maximum tokens (may be reduced by autocompact buffer)."""

    rawMaxTokens: int
    """Raw model context window size."""

    percentage: float
    """Percentage of context window used (0-100)."""

    model: str
    """Model name the context usage is calculated for."""

    isAutoCompactEnabled: bool
    """Whether autocompact is enabled for this session."""

    memoryFiles: list[dict[str, Any]]
    """CLAUDE.md and memory files loaded, with path, type, and token counts."""

    mcpTools: list[dict[str, Any]]
    """MCP tools with name, serverName, tokens, and isLoaded status."""

    agents: list[dict[str, Any]]
    """Agent definitions with agentType, source, and token counts."""

    gridRows: list[list[dict[str, Any]]]
    """Visual grid representation used by the CLI context display."""

    autoCompactThreshold: NotRequired[int]
    """Token threshold at which autocompact triggers."""

    deferredBuiltinTools: NotRequired[list[dict[str, Any]]]
    """Built-in tools deferred from the initial tool list."""

    systemTools: NotRequired[list[dict[str, Any]]]
    """System (built-in) tools with name and token counts."""

    systemPromptSections: NotRequired[list[dict[str, Any]]]
    """System prompt sections with name and token counts."""

    slashCommands: NotRequired[dict[str, Any]]
    """Slash command usage summary."""

    skills: NotRequired[dict[str, Any]]
    """Skill usage summary with frontmatter breakdown."""

    messageBreakdown: NotRequired[dict[str, Any]]
    """Detailed breakdown of message tokens by type (tool calls, results, etc.)."""

    apiUsage: NotRequired[dict[str, Any] | None]
    """Cumulative API usage for the session."""


class SdkPluginConfig(TypedDict):
    """SDK plugin configuration.

    Currently only local plugins are supported via the 'local' type.
    """

    type: Literal["local"]
    path: str


# Sandbox configuration types
class SandboxTlsTerminateConfig(TypedDict, total=False):
    """TLS termination settings for the sandbox's network proxy.

    Attributes:
        caCertPath: Path to the CA certificate. Omit both paths to have the
            sandbox generate a certificate for the session.
        caKeyPath: Path to the CA private key.
    """

    caCertPath: str
    caKeyPath: str


class SandboxNetworkConfig(TypedDict, total=False):
    """Network configuration for sandbox.

    Attributes:
        allowedDomains: Domain names that sandboxed processes can access.
        deniedDomains: Domains that are always blocked, even if matched by allowedDomains.
        strictAllowlist: When true, hosts not in allowedDomains are denied instead
            of prompting. Applies to sandboxed commands only.
        allowManagedDomainsOnly: When true in managed settings, only managed-settings allowedDomains are respected.
        allowUnixSockets: Unix socket paths accessible in sandbox (e.g., SSH agents).
        allowAllUnixSockets: Allow all Unix sockets (less secure).
        allowLocalBinding: Allow binding to localhost ports (macOS only).
        allowMachLookup: macOS only: XPC/Mach service names to allow (supports trailing wildcard).
        httpProxyPort: HTTP proxy port if bringing your own proxy.
        socksProxyPort: SOCKS5 proxy port if bringing your own proxy.
        tlsTerminate: Experimental. Lets the sandbox's proxy see HTTPS request
            bodies, using the given CA certificate and key.
    """

    allowedDomains: list[str]
    deniedDomains: list[str]
    strictAllowlist: bool
    allowManagedDomainsOnly: bool
    allowUnixSockets: list[str]
    allowAllUnixSockets: bool
    allowLocalBinding: bool
    allowMachLookup: list[str]
    httpProxyPort: int
    socksProxyPort: int
    tlsTerminate: SandboxTlsTerminateConfig


class SandboxFilesystemConfig(TypedDict, total=False):
    """Filesystem access for sandboxed commands.

    Attributes:
        allowWrite: Extra paths sandboxed commands may write. Combined with
            paths from Edit allow rules.
        denyWrite: Paths sandboxed commands may not write. Combined with paths
            from Edit deny rules.
        denyRead: Paths sandboxed commands may not read. Combined with paths
            from Read deny rules.
        allowRead: Paths inside denyRead that may be read again.
        allowManagedReadPathsOnly: When true in managed settings, only
            managed-settings allowRead paths are used.
        disabled: macOS and Linux only: turn off filesystem isolation while
            keeping network isolation, which also drops denyRead,
            credentials.files deny entries, and mask entries that Claude Code
            denies because it can't mask them. Default: False
    """

    allowWrite: list[str]
    denyWrite: list[str]
    denyRead: list[str]
    allowRead: list[str]
    allowManagedReadPathsOnly: bool
    disabled: bool


class SandboxCredentialFileEntry(TypedDict, total=False):
    """A credential file or directory to protect from sandboxed commands.

    Attributes:
        path: Path to the file or directory.
        mode: "deny" blocks reads; "mask" shows sandboxed commands a
            placeholder that the proxy swaps for the real value on the way out.
            On macOS and Windows, "mask" works like "deny".
        extract: Regex whose first group marks each value to mask, instead
            of masking the whole file. "mask" only.
        onExtractNoMatch: What to do when nothing matches: "warn" (default)
            leaves the file readable as it is, "deny" blocks reading it, and
            "error" stops at sandbox setup. "mask" only.
        decode: Set to "jwt" to mask JSON Web Tokens. "mask" only.
        maskClaims: Token claims to mask instead of the whole token. Requires
            decode. "mask" only.
        maskDuplicates: Also mask copies of each value found elsewhere in the
            file. "mask" only.
        injectHosts: Hosts the real value is sent to. "mask" only.
    """

    path: Required[str]
    mode: Required[Literal["deny", "mask"]]
    extract: str
    onExtractNoMatch: Literal["warn", "deny", "error"]
    decode: Literal["jwt"]
    maskClaims: list[str]
    maskDuplicates: bool
    injectHosts: list[str]


class SandboxCredentialEnvVarEntry(TypedDict, total=False):
    """An environment variable to protect from sandboxed commands.

    Attributes:
        name: Variable name.
        mode: "deny" unsets the variable; "mask" shows sandboxed commands a
            placeholder that the proxy swaps for the real value on the way out.
        extract: Regex whose first group marks each value to mask, instead
            of masking the whole value. "mask" only.
        onExtractNoMatch: What to do when nothing matches: "warn" (default)
            leaves the variable unmasked, "deny" unsets it, and "error" stops
            at sandbox setup. With decode, only "warn" is accepted. "mask" only.
        decode: Set to "jwt" to mask a JSON Web Token. Cannot be combined with
            extract. "mask" only.
        maskClaims: Token claims to mask instead of the whole token. Requires
            decode. "mask" only.
        injectHosts: Hosts the real value is sent to. "mask" only.
    """

    name: Required[str]
    mode: Required[Literal["deny", "mask"]]
    extract: str
    onExtractNoMatch: Literal["warn", "deny", "error"]
    decode: Literal["jwt"]
    maskClaims: list[str]
    injectHosts: list[str]


class SandboxAwsPair(TypedDict, total=False):
    """Masked environment variables that together hold one AWS credential.

    Attributes:
        accessKeyIdVar: Variable holding the access key ID.
        secretAccessKeyVar: Variable holding the secret access key.
        sessionTokenVar: Variable holding the session token, if any.
    """

    accessKeyIdVar: Required[str]
    secretAccessKeyVar: Required[str]
    sessionTokenVar: str


class SandboxSigv4Config(TypedDict, total=False):
    """How to handle AWS requests the proxy cannot re-sign.

    "deny" refuses the request; "passthrough" forwards it without re-signing.

    Attributes:
        streaming: Streaming uploads with per-chunk signatures. Default: "deny"
        presigned: Presigned URLs. Default: "deny"
        sigv4a: SigV4A asymmetric signatures. Default: "deny"
    """

    streaming: Literal["deny", "passthrough"]
    presigned: Literal["deny", "passthrough"]
    sigv4a: Literal["deny", "passthrough"]


class SandboxCredentialsConfig(TypedDict, total=False):
    """Credentials to hide from sandboxed commands.

    Attributes:
        preset: "standard" keeps sandboxed commands from reading well-known
            credential stores, such as ~/.ssh and ~/.aws; "none" turns that
            off. Needs Claude Code 2.1.341 or later. Default: "standard"
        files: Credential files or directories to protect.
        envVars: Environment variables to protect.
        allowPlaintextInject: Allow the real value to be sent over plain HTTP.
            Default: False
        awsPairs: Masked variables that form one AWS credential, for variable
            names other than the standard AWS ones.
        sigv4: How to handle AWS requests the proxy cannot re-sign.
    """

    preset: Literal["standard", "none"]
    files: list[SandboxCredentialFileEntry]
    envVars: list[SandboxCredentialEnvVarEntry]
    allowPlaintextInject: bool
    awsPairs: list[SandboxAwsPair]
    sigv4: SandboxSigv4Config


class SandboxRipgrepConfig(TypedDict, total=False):
    """A custom ripgrep command.

    Attributes:
        command: The ripgrep executable to run.
        args: Arguments to pass to it.
    """

    command: Required[str]
    args: list[str]


SandboxIgnoreViolations: TypeAlias = dict[str, list[str]]
"""Sandbox violations to leave unreported.

Maps a command pattern to a list of strings. A violation is left unreported
when the command's text contains the pattern and the violation's text
contains one of the strings. The pattern ``"*"`` matches every command.
Both checks are plain substring matches, not globs.

Example: ``{"*": ["/etc/hosts"]}`` leaves violations that mention
``/etc/hosts`` unreported for every command.

This only affects which violations are reported, not what the sandbox blocks.
"""


class SandboxSettings(TypedDict, total=False):
    """Sandbox settings configuration.

    This controls the sandbox Claude Code runs Bash commands in: whether it is
    on, and what sandboxed commands may read, write and reach. These settings
    apply to sandboxed commands only. Claude Code's own tools, such as Read,
    Edit and WebFetch, follow permission rules, and Read and Edit rules also
    add to the sandbox's filesystem lists.

    When ``ClaudeAgentOptions.settings`` also has a ``sandbox`` block, the
    two are combined; see ``ClaudeAgentOptions.sandbox``.

    Attributes:
        enabled: Enable bash sandboxing (macOS/Linux only). Default: False
        failIfUnavailable: Exit with an error at startup when enabled is true
            but the sandbox cannot start. When False, commands run unsandboxed
            with a warning instead. Default: False
        autoAllowBashIfSandboxed: Auto-approve bash commands when sandboxed. Default: True
        excludedCommands: Commands that should run outside the sandbox (e.g., ["git", "docker"])
        allowUnsandboxedCommands: Allow commands to bypass sandbox via dangerouslyDisableSandbox.
            When False, all commands must run sandboxed (or be in excludedCommands). Default: True
        network: Network configuration for sandbox.
        filesystem: Filesystem access for sandboxed commands.
        credentials: Credential files and environment variables to hide from
            sandboxed commands.
        ignoreViolations: Violations to leave unreported, as a map of command
            pattern (``"*"`` for every command) to substrings of the violation
            text. See ``SandboxIgnoreViolations``.
        enableWeakerNestedSandbox: Enable weaker sandbox for unprivileged Docker environments
            (Linux only). Reduces security. Default: False
        enableWeakerNetworkIsolation: macOS only: allow access to the trustd
            service, which some tools need to check TLS certificates through
            a custom proxy. Reduces security. Default: False
        allowAppleEvents: macOS only: allow sandboxed commands to send Apple
            Events, which lets them launch other applications outside the
            sandbox. Default: False
        ripgrep: A custom ripgrep command.

    Example:
        ```python
        sandbox_settings: SandboxSettings = {
            "enabled": True,
            "autoAllowBashIfSandboxed": True,
            "excludedCommands": ["docker"],
            "network": {
                "allowUnixSockets": ["/var/run/docker.sock"],
                "allowLocalBinding": True
            },
            "filesystem": {"denyRead": ["~/.ssh"]},
        }
        ```
    """

    enabled: bool
    failIfUnavailable: bool
    autoAllowBashIfSandboxed: bool
    excludedCommands: list[str]
    allowUnsandboxedCommands: bool
    network: SandboxNetworkConfig
    filesystem: SandboxFilesystemConfig
    credentials: SandboxCredentialsConfig
    ignoreViolations: SandboxIgnoreViolations
    enableWeakerNestedSandbox: bool
    enableWeakerNetworkIsolation: bool
    allowAppleEvents: bool
    ripgrep: SandboxRipgrepConfig


# Content block types
@dataclass
class TextBlock:
    """Text content block."""

    text: str


@dataclass
class ThinkingBlock:
    """Thinking content block."""

    thinking: str
    signature: str


@dataclass
class ToolUseBlock:
    """Tool use content block."""

    id: str
    name: str
    input: dict[str, Any]


@dataclass
class ToolResultBlock:
    """Tool result content block."""

    tool_use_id: str
    content: str | list[dict[str, Any]] | None = None
    is_error: bool | None = None


ServerToolName = Literal[
    "advisor",
    "web_search",
    "web_fetch",
    "code_execution",
    "bash_code_execution",
    "text_editor_code_execution",
    "tool_search_tool_regex",
    "tool_search_tool_bm25",
]


@dataclass
class ServerToolUseBlock:
    """Server-side tool use block (e.g. advisor, web_search, web_fetch).

    These are tools the API executes server-side on the model's behalf, so they
    appear in the message stream alongside regular `tool_use` blocks but the
    caller never needs to return a result. `name` is a discriminator — branch
    on it to know which server tool was invoked.
    """

    id: str
    name: ServerToolName
    input: dict[str, Any]


@dataclass
class ServerToolResultBlock:
    """Result block returned for a server-side tool call.

    Mirrors `ToolResultBlock`'s shape. `content` is the raw dict from the
    API, opaque to this layer — callers that care about a specific server
    tool's result schema can inspect `content["type"]`.
    """

    tool_use_id: str
    content: dict[str, Any]


ContentBlock = (
    TextBlock
    | ThinkingBlock
    | ToolUseBlock
    | ToolResultBlock
    | ServerToolUseBlock
    | ServerToolResultBlock
)


# Message types
AssistantMessageError = Literal[
    "authentication_failed",
    "billing_error",
    "rate_limit",
    "invalid_request",
    "server_error",
    "unknown",
]


MessageOriginKind = Literal[
    "human",
    "channel",
    "peer",
    "task-notification",
    "coordinator",
    "unclassified",
    "observer",
    "auto-continuation",
    "observer-activity",
]
"""Known values of ``MessageOrigin["kind"]``. Newer CLI versions may emit
kinds not listed here; treat anything unrecognized as "not human"."""

TaskNotificationOriginSubkind = Literal["scheduled-trigger", "peer-send-message"]
"""Values of ``MessageOrigin["subkind"]`` for ``kind == "task-notification"``."""

# Functional syntax because ``from`` is a keyword.
MessageOrigin = TypedDict(
    "MessageOrigin",
    {
        # Discriminator. See MessageOriginKind.
        "kind": Required[MessageOriginKind],
        # kind == "channel": name of the MCP server the message arrived on.
        "server": str,
        # kind == "peer" / "observer": sender address. Sender-asserted — use it
        # for reply routing / display, never as proof of identity.
        "from": str,
        # kind == "peer": sender display name, already normalized by the CLI
        # (control characters stripped, trimmed, length-capped).
        "name": str,
        # kind == "peer": the sender's host-openable session id, if its host
        # provided one. A navigation target only.
        "fromSession": str,
        # kind == "peer" / "observer": task id of the in-process background
        # subagent that sent this message. Absent for cross-session peers.
        "senderTaskId": str,
        # kind == "peer": decoded message body with the peer envelope stripped
        # (byte-exact with what the model saw). Render this instead of
        # re-parsing the message text.
        "body": str,
        # kind == "peer": kernel-verified pid of the process that connected to
        # this session's local messaging socket (the *connecting* process —
        # for relayed traffic that is the relay). Absent when unverifiable.
        "verifiedPeerPid": int,
        # kind == "task-notification": present when the delivery is the fired
        # prompt of a scheduled task ("scheduled-trigger") or a message sent
        # from another of the user's sessions ("peer-send-message"). Absent for
        # ordinary background-task notifications.
        "subkind": TaskNotificationOriginSubkind,
    },
    total=False,
)
"""Provenance of a user-role message, and — on a :class:`ResultMessage` — of
the message that triggered that turn.

In streaming-input mode a single connection interleaves the turns you send
with turns the session injects on its own (background-task notifications,
scheduled-task prompts, MCP channel messages, messages relayed from peer
sessions, ...). ``origin`` tells you what started a turn. It does not tell
you whether a :class:`ResultMessage` covers *your* prompt: a prompt sent while
an injected turn is running can be answered inside that turn, and the result
then carries the injected turn's origin. To match a result to your prompts,
send each one with a ``uuid`` and look for it in the result::

    uuids = result.user_message_uuids or []
    if my_uuid == result.user_message_uuid or my_uuid in uuids:
        ...  # this turn took in the prompt sent with my_uuid

Read with ``receive_messages()``: ``receive_response()`` stops at the first
result, which can be an injected turn's. See
:attr:`ResultMessage.user_message_uuid` for how to send the ``uuid``. Prompts
sent as a plain string have none; for those, ``origin`` being ``None`` or of
kind ``human`` is only a best effort.

Only ``kind`` is always present; the remaining keys depend on ``kind`` as
noted on each field. ``None``/absent means the CLI did not attribute the
message: prompts you send through :func:`query` or
:meth:`ClaudeSDKClient.query` arrive that way unless you stamp
``"origin": {"kind": "human"}`` on the message dict yourself (only the
``human`` kind is honored from an SDK host). The dict is passed through from
the CLI as-is and may carry additional undocumented keys.
"""


@dataclass
class UserMessage:
    """User message."""

    content: str | list[ContentBlock]
    uuid: str | None = None
    parent_tool_use_id: str | None = None
    tool_use_result: Any = None
    """The tool's own result, passed through as the CLI sent it. Often a dict
    for built-in tools, but it can be a list (MCP tools) or a string (failed or
    denied calls), so check its type before reading keys."""
    origin: MessageOrigin | None = None
    """Provenance of this message — see :class:`MessageOrigin`. ``None`` when
    the CLI did not attribute it. Populated on injected turns (task
    notifications, channel/peer messages, ...) and on user messages the CLI
    replays; tool-result messages never carry it."""


@dataclass
class AssistantMessage:
    """Assistant message with content blocks."""

    content: list[ContentBlock]
    model: str
    parent_tool_use_id: str | None = None
    error: AssistantMessageError | None = None
    usage: dict[str, Any] | None = None
    message_id: str | None = None
    stop_reason: str | None = None
    session_id: str | None = None
    uuid: str | None = None
    user_message_uuid: str | None = None
    """``uuid`` of the user message this turn is answering — see
    :attr:`ResultMessage.user_message_uuid`. Set on the first top-level
    assistant message after that value is set or changes, which can be partway
    through a turn; ``None`` on all others."""
    user_message_uuids: list[str] | None = None
    """``uuid`` of every user message this turn has taken in so far. Set on the
    same messages as ``user_message_uuid``, except on older CLIs. A message
    taken in later may be listed only on the result — see
    :attr:`ResultMessage.user_message_uuids`."""


@dataclass
class SystemMessage:
    """System message with metadata.

    For ``subtype == "init"``, ``data`` is the session metadata frame
    described by :class:`SystemInitData`.
    """

    subtype: str
    data: dict[str, Any]


class SystemInitMcpServer(TypedDict):
    """An MCP server listed in :class:`SystemInitData`."""

    name: str
    status: str
    source: NotRequired[str]
    """Where the server definition came from: ``"sdk"``, ``"plugin"``, or a
    config scope such as ``"user"`` or ``"project"``. Absent on CLIs that
    predate the field."""


class SystemInitPlugin(TypedDict):
    """A loaded plugin listed in :class:`SystemInitData`."""

    name: str
    path: str
    version: NotRequired[str]
    """The version declared in the plugin's manifest, verbatim. Omitted when
    the manifest declares none."""


class SystemInitPluginError(TypedDict):
    """A plugin load failure listed in :class:`SystemInitData`."""

    plugin: str
    """``name@marketplace``, or a positional tag such as ``inline[0]`` or
    ``synced[0]`` when a directory entry failed before it had a name."""
    type: str
    """Failure category from an open set (e.g. ``"path-not-found"``,
    ``"manifest-validation-error"``). Treat unknown values as a generic
    failure."""
    message: str
    path: NotRequired[str]
    """Present only when a ``plugins``, ``--plugin-dir`` or synced directory
    entry did not load at all: that entry's path, resolved against the cwd.
    Use it to match a positional ``plugin`` tag to your entry."""


# Fast mode state reported in SystemInitData.
FastModeState = Literal["off", "cooldown", "on"]

# Why fast mode can't serve right now, reported in SystemInitData. Newer CLIs
# may send values not listed here.
FastModeDisabledReason = Literal[
    "free",
    "preference",
    "extra_usage_disabled",
    "network_error",
    "unknown",
    "not_first_party",
    "disabled_by_env",
    "model_not_allowed",
    "sdk_opt_in_required",
    "pending",
]


class SystemInitData(TypedDict):
    """Shape of :attr:`SystemMessage.data` for a ``system``/``init`` message.

    The CLI emits this session metadata at the start of each turn: model,
    working directory, tools, MCP servers, slash commands, permission mode,
    and the capabilities list for feature detection. Mirrors the fields the
    TypeScript SDK reference documents for ``SDKSystemMessage``, with the same
    key names as on the wire.

    The parser does not validate the payload, so this describes what the CLI
    sends rather than a guarantee. Narrow with a cast once you have checked
    the subtype::

        if isinstance(msg, SystemMessage) and msg.subtype == "init":
            init = cast(SystemInitData, msg.data)
            print(init["model"], init.get("capabilities", []))
    """

    type: Literal["system"]
    subtype: Literal["init"]
    uuid: str
    session_id: str
    agents: NotRequired[list[str]]
    apiKeySource: str
    """Where the API credential came from: ``"ANTHROPIC_API_KEY"``,
    ``"apiKeyHelper"``, ``"/login managed key"``, or ``"none"`` (no API key
    in use, e.g. a claude.ai login or a third-party cloud provider)."""
    betas: NotRequired[list[str]]
    claude_code_version: str
    cwd: str
    tools: list[str]
    mcp_servers: list[SystemInitMcpServer]
    model: str
    permissionMode: PermissionMode
    slash_commands: list[str]
    terminal_slash_commands: NotRequired[list[str]]
    """Entries of ``slash_commands`` whose interface is bound to the local
    terminal (e.g. ``exit``). Present only when non-empty."""
    output_style: str
    skills: list[str]
    plugins: list[SystemInitPlugin]
    plugin_errors: NotRequired[list[SystemInitPluginError]]
    """Plugin load failures. The CLI omits the key when nothing failed, but
    an omitted key does not by itself assert a clean load (older CLIs and
    some hosted sessions never send it)."""
    fast_mode_state: NotRequired[FastModeState]
    fast_mode_disabled_reason: NotRequired[FastModeDisabledReason]
    """Names the check that blocks fast mode, when something does."""
    capabilities: NotRequired[list[str]]
    """Protocol capabilities this CLI supports (e.g.
    ``"interrupt_receipt_v1"``), for feature detection instead of comparing
    ``claude_code_version``. Open set: ignore values you don't recognize.
    Absent on CLIs before 2.1.205."""


class TaskUsage(TypedDict):
    """Usage statistics reported in task_progress and task_notification messages."""

    total_tokens: int
    tool_uses: int
    duration_ms: int


# Possible status values for a task_notification message.
TaskNotificationStatus = Literal["completed", "failed", "stopped"]


# Possible status values reported inside a ``task_updated`` patch.
# ``pending``/``running``/``paused`` are non-terminal; ``completed``/``failed``/
# ``killed`` are terminal. Note ``task_updated`` reports the raw ``killed``; the
# CLI maps that to ``stopped`` only when it emits a ``task_notification``.
TaskUpdatedStatus = Literal[
    "pending", "running", "paused", "completed", "failed", "killed"
]


# Task statuses that mean the task has finished and should be cleared from any
# "active task" tracking. This set spans both lifecycle vocabularies:
# ``task_notification`` reports ``stopped`` (the CLI's mapped form of a killed
# task) while ``task_updated`` reports the raw ``killed``. Consumers should treat
# the ``status`` of a ``TaskNotificationMessage`` and a ``TaskUpdatedMessage``
# the same way.
TERMINAL_TASK_STATUSES: frozenset[str] = frozenset(
    {"completed", "failed", "stopped", "killed"}
)


@dataclass
class TaskStartedMessage(SystemMessage):
    """System message emitted when a task starts.

    Subclass of SystemMessage: existing ``isinstance(msg, SystemMessage)`` and
    ``case SystemMessage()`` checks continue to match. The base ``subtype``
    and ``data`` fields remain populated with the raw payload.
    """

    task_id: str
    description: str
    uuid: str
    session_id: str
    tool_use_id: str | None = None
    task_type: str | None = None


@dataclass
class TaskProgressMessage(SystemMessage):
    """System message emitted while a task is in progress.

    Subclass of SystemMessage: existing ``isinstance(msg, SystemMessage)`` and
    ``case SystemMessage()`` checks continue to match. The base ``subtype``
    and ``data`` fields remain populated with the raw payload.
    """

    task_id: str
    description: str
    usage: TaskUsage
    uuid: str
    session_id: str
    tool_use_id: str | None = None
    last_tool_name: str | None = None


@dataclass
class TaskNotificationMessage(SystemMessage):
    """System message emitted when a task completes, fails, or is stopped.

    Note: not every terminal task emits this message. Background tasks may
    instead report completion only via a :class:`TaskUpdatedMessage` whose
    ``patch.status`` is terminal (see ``TERMINAL_TASK_STATUSES``). Consumers
    tracking active task IDs should clear them on a terminal status from
    *either* message — see :class:`TaskUpdatedMessage`.

    Subclass of SystemMessage: existing ``isinstance(msg, SystemMessage)`` and
    ``case SystemMessage()`` checks continue to match. The base ``subtype``
    and ``data`` fields remain populated with the raw payload.
    """

    task_id: str
    status: TaskNotificationStatus
    output_file: str
    summary: str
    uuid: str
    session_id: str
    tool_use_id: str | None = None
    usage: TaskUsage | None = None


@dataclass
class TaskUpdatedMessage(SystemMessage):
    """System message emitted when a background task's state changes.

    The CLI emits ``system``/``task_updated`` events as a task moves through its
    lifecycle. ``patch`` carries the changed fields (e.g. ``status``,
    ``end_time``); when ``patch.status`` is terminal (see
    ``TERMINAL_TASK_STATUSES``) the task has finished.

    Lifecycle note: a background task's terminal state can arrive *only* as a
    ``TaskUpdatedMessage`` with no accompanying ``TaskNotificationMessage`` — for
    example a task stopped via ``TaskStop`` reports ``status="killed"`` here, and
    the matching notification is sometimes suppressed. Consumers that track
    active task IDs should therefore clear them on a terminal status (see
    ``TERMINAL_TASK_STATUSES``) from *either* a ``TaskNotificationMessage`` or a
    ``TaskUpdatedMessage``.

    Subclass of SystemMessage: existing ``isinstance(msg, SystemMessage)`` and
    ``case SystemMessage()`` checks continue to match. The base ``subtype`` and
    ``data`` fields remain populated with the raw payload.
    """

    task_id: str
    patch: dict[str, Any]
    status: TaskUpdatedStatus | None = None
    session_id: str | None = None
    uuid: str | None = None


@dataclass
class MirrorErrorMessage(SystemMessage):
    """System message emitted when a :meth:`SessionStore.append` call fails.

    Non-fatal — the local-disk transcript is already durable, so the session
    continues unaffected. The failed batch has been dropped (retries exhausted,
    or a single attempt timed out; see :meth:`SessionStore.append`), so the
    external store may be missing it. A timed-out ``append()`` may still land.

    Subclass of SystemMessage: existing ``isinstance(msg, SystemMessage)`` and
    ``case SystemMessage()`` checks continue to match. The base ``subtype``
    field is ``"mirror_error"`` and ``data`` carries the raw payload.
    """

    key: "SessionKey | None" = None
    error: str = ""


@dataclass
class DeferredToolUse:
    """Tool use that was deferred by a PreToolUse hook returning ``"defer"``.

    When a PreToolUse hook returns ``permissionDecision: "defer"``, the run
    stops and the result message carries the deferred tool call here so the
    caller can inspect it and decide whether to resume.
    """

    id: str
    name: str
    input: dict[str, Any]


class ModelUsage(TypedDict):
    """Per-model token usage and cost breakdown.

    Keys match the TypeScript SDK's ``ModelUsage`` shape (camelCase), since
    the value is passed through verbatim from the CLI's ``modelUsage`` field.
    """

    inputTokens: int
    outputTokens: int
    cacheReadInputTokens: int
    cacheCreationInputTokens: int
    webSearchRequests: int
    costUSD: float
    contextWindow: int
    maxOutputTokens: int
    canonicalModel: NotRequired[str]
    """Canonical model id used for the pricing lookup (e.g.
    ``'claude-opus-4-7'``). May differ from the raw model string this entry
    is keyed by (provider-specific ids, aliases)."""
    provider: NotRequired[str]
    """API provider that served this model (``'firstParty'``, ``'bedrock'``,
    ``'vertex'``, ``'foundry'``, ``'anthropicAws'``, ``'anthropicGoogleCloud'``,
    ``'mantle'``, ``'gateway'``)."""


@dataclass
class ResultMessage:
    """Result message with cost and usage information."""

    subtype: str
    duration_ms: int
    duration_api_ms: int
    is_error: bool
    num_turns: int
    session_id: str
    stop_reason: str | None = None
    total_cost_usd: float | None = None
    usage: dict[str, Any] | None = None
    result: str | None = None
    structured_output: Any = None
    model_usage: dict[str, ModelUsage] | None = None
    permission_denials: list[Any] | None = None
    deferred_tool_use: DeferredToolUse | None = None
    errors: list[str] | None = None
    # HTTP status code (e.g. 429, 500, 529) of the failing API call when
    # ``is_error`` is True and ``subtype`` is "success"; None otherwise.
    # Emitted by the CLI since v2.1.110. Safe to log (no message content).
    api_error_status: int | None = None
    uuid: str | None = None
    terminal_reason: str | None = None
    """Why the query loop terminated (e.g. ``"completed"``, ``"max_turns"``,
    ``"aborted_streaming"``). A value of ``"aborted_streaming"`` or
    ``"aborted_tools"`` indicates the turn was cancelled (via
    :meth:`ClaudeSDKClient.interrupt` or an ``interrupt`` control request).
    ``None`` when the CLI did not report a terminal reason (older CLI
    versions, or a result that bypassed the query loop such as a local
    slash command). Mirrors the TypeScript SDK's
    ``SDKResultMessage.terminal_reason``."""
    origin: MessageOrigin | None = None
    """Origin of the user message that triggered this turn — see
    :class:`MessageOrigin`. Describes only what *started* the turn, such as a
    background-task notification (``{"kind": "task-notification"}``). A prompt
    sent while an injected turn is running can be answered inside that turn,
    and the result then carries the injected turn's origin, so match
    ``user_message_uuids`` to find the result for a given prompt."""
    user_message_uuid: str | None = None
    """``uuid`` of the user message that started this turn (the last one, if
    several were merged to start it). On an injected turn, the last user
    message taken in while it was running.

    Covers only messages sent as dicts with a top-level ``uuid`` string; prompts
    passed as a plain string have none, unless
    :attr:`ClaudeAgentOptions.wait_for_background_agents` is on. Use a new uuid
    for every message, as the CLI can skip one whose uuid it has already seen.
    ``None`` when the turn took in no such message, or on older CLIs. Set on
    error results too, so check ``terminal_reason`` and ``is_error`` before
    treating the message as answered. Mirrors the TypeScript SDK's
    ``SDKResultMessage.user_message_uuid``."""
    user_message_uuids: list[str] | None = None
    """``uuid`` of every user message this turn took in, in order: those that
    started it, then any sent while it was running. The CLI lists at most 64,
    so a uuid missing from a full list may still have been taken in. Can be
    empty on an interrupted turn. ``None`` when ``user_message_uuid`` is
    ``None`` for any other reason, and also on some error results and older
    CLIs that report only ``user_message_uuid``. Mirrors the TypeScript SDK's
    ``SDKResultMessage.user_message_uuids``."""


@dataclass
class StreamEvent:
    """Stream event for partial message updates during streaming."""

    uuid: str
    session_id: str
    event: dict[str, Any]  # The raw Anthropic API stream event
    parent_tool_use_id: str | None = None
    user_message_uuid: str | None = None
    """``uuid`` of the user message this turn is answering — see
    :attr:`ResultMessage.user_message_uuid`. Set on the first top-level non-ping
    event after that value is set or changes, which can be partway through a
    turn; ``None`` on all others."""
    user_message_uuids: list[str] | None = None
    """``uuid`` of every user message this turn has taken in so far. Set on the
    same events as ``user_message_uuid``, except on older CLIs. A message taken
    in later may be listed only on the result — see
    :attr:`ResultMessage.user_message_uuids`."""


# Rate limit types — see https://docs.claude.com/en/docs/claude-code/rate-limits
RateLimitStatus = Literal["allowed", "allowed_warning", "rejected"]
RateLimitType = Literal[
    "five_hour", "seven_day", "seven_day_opus", "seven_day_sonnet", "overage"
]


@dataclass
class RateLimitInfo:
    """Rate limit status emitted by the CLI when rate limit state changes.

    Attributes:
        status: Current rate limit status. ``allowed`` means within the limit;
            ``allowed_warning`` means approaching the limit; ``rejected`` means
            the limit has been hit.
        resets_at: Unix timestamp when the rate limit window resets.
        rate_limit_type: Which rate limit window applies.
        utilization: Fraction of the rate limit consumed (0.0 - 1.0).
        overage_status: Status of overage/pay-as-you-go usage if applicable.
        overage_resets_at: Unix timestamp when overage window resets.
        overage_disabled_reason: Why overage is unavailable if status is rejected.
        raw: Full raw dict from the CLI, including any fields not modeled above.
    """

    status: RateLimitStatus
    resets_at: int | None = None
    rate_limit_type: RateLimitType | None = None
    utilization: float | None = None
    overage_status: RateLimitStatus | None = None
    overage_resets_at: int | None = None
    overage_disabled_reason: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class RateLimitEvent:
    """Rate limit event emitted when rate limit info changes.

    The CLI emits this whenever the rate limit status transitions (e.g. from
    ``allowed`` to ``allowed_warning``). Use this to warn users before they
    hit a hard limit, or to gracefully back off when ``status == "rejected"``.
    """

    rate_limit_info: RateLimitInfo
    uuid: str
    session_id: str


@dataclass
class ConversationResetMessage:
    """Emitted when the session's conversation is replaced without ending the
    connection — e.g. after ``/clear`` or any other flow that discards the
    transcript mid-session.

    In streaming input mode a single connection can carry many user turns, and
    a reset clears the conversation history *and* zeroes the running totals
    reported on subsequent :class:`ResultMessage` objects (e.g.
    ``total_cost_usd``). If you accumulate those totals across a long-lived
    session, snapshot them when this message arrives.

    Attributes:
        new_conversation_id: Opaque identifier for the fresh conversation, for
            UIs to key an empty transcript on (and discard any cached session
            title). This is *not* the new ``session_id``: read that from the next
            :class:`ResultMessage`.
        uuid: Unique ID of this message.
        session_id: ID of the session that was reset. Messages that arrive right
            after this one can still carry it.
    """

    new_conversation_id: str
    uuid: str
    session_id: str


@dataclass
class HookEventMessage(SystemMessage):
    """Hook event emitted by the CLI when ``include_hook_events`` is enabled.

    When ``ClaudeAgentOptions.include_hook_events`` is ``True``, the CLI emits
    hook lifecycle events (PreToolUse, PostToolUse, Stop, etc.) into the
    message stream. Each event is identified by ``hook_event_name`` and the
    full raw payload is available in ``data``.

    These arrive on the wire as ``{"type": "system", "subtype":
    "hook_started" | "hook_response", "hook_event": "PreToolUse", ...}``.

    Subclass of SystemMessage: existing ``isinstance(msg, SystemMessage)`` and
    ``case SystemMessage()`` checks continue to match. The base ``subtype``
    and ``data`` fields remain populated with the raw payload.

    Attributes:
        subtype: Lifecycle phase — ``"hook_started"`` when a hook begins
            executing, ``"hook_response"`` when it completes (the latter
            carries ``output``, ``exit_code``, and ``outcome`` keys in
            ``data``).
        hook_event_name: Name of the hook event (e.g. ``"PreToolUse"``,
            ``"PostToolUse"``, ``"Stop"``).
        data: Full raw event dict from the CLI, including any
            event-specific fields not modeled here.
        session_id: Session ID the event belongs to, if present.
        uuid: Unique ID of the event, if present.
    """

    hook_event_name: str = ""
    session_id: str | None = None
    uuid: str | None = None


Message = (
    UserMessage
    | AssistantMessage
    | SystemMessage
    | ResultMessage
    | StreamEvent
    | RateLimitEvent
    | ConversationResetMessage
)


# ---------------------------------------------------------------------------
# Session Store Types
# ---------------------------------------------------------------------------


class SessionKey(TypedDict):
    """Identifies a session transcript or subagent transcript in a store.

    Main transcripts have no ``subpath``; subagent transcripts include a
    ``subpath`` like ``"subagents/agent-{id}"`` that mirrors the on-disk
    directory structure.
    """

    project_key: str
    """Caller-defined scope. Default: sanitized cwd. Multi-tenant deployments
    should set this to a tenant ID or project name. Paths longer than 200
    characters are truncated and suffixed with a portable djb2 hash so the
    same path yields the same key across runtimes."""

    session_id: str

    subpath: NotRequired[str]
    """Omit for the main transcript; set for subagent files. Empty string is
    invalid — omit the field for the main transcript. Opaque to the adapter —
    just use it as a storage key suffix."""


class SessionStoreEntry(TypedDict, total=False):
    """One JSONL transcript line as observed by a :class:`SessionStore` adapter.

    The concrete shape is the CLI's on-disk transcript format (a large
    discriminated union). That union is internal, so this is a minimal
    structural supertype — adapters should treat entries as pass-through
    blobs; round-tripping ``json.dumps``/``json.loads`` is the only
    required invariant.
    """

    type: Required[str]
    uuid: str
    timestamp: str
    # Additional fields are opaque JSON — adapters must pass them through.


class SessionStoreListEntry(TypedDict):
    """Entry returned by :meth:`SessionStore.list_sessions`."""

    session_id: str
    mtime: int
    """Last-modified time in Unix epoch milliseconds. Adapters without native
    modification time (e.g. Redis) must maintain their own index."""


class SessionSummaryEntry(TypedDict):
    """Incrementally-maintained session summary.

    Stores obtain this from :func:`fold_session_summary` inside
    :meth:`SessionStore.append` and persist it verbatim; they return the
    full set from :meth:`SessionStore.list_session_summaries`. The ``data``
    field is opaque SDK-owned state — stores MUST NOT interpret it.
    """

    session_id: str
    mtime: int
    """Storage write time of the sidecar, in Unix epoch milliseconds. Must use
    the same clock source as the ``mtime`` returned by
    :meth:`SessionStore.list_sessions` for this session — typically file
    mtime, S3 ``LastModified``, Postgres ``updated_at``, or whatever native
    timestamp the adapter surfaces. Do NOT derive this from entry ISO
    timestamps: adapters that write in batches with any persist latency
    (every real backend) would report storage times strictly later than the
    last entry's timestamp, making every sidecar appear stale and defeating
    the fast-path staleness check in ``list_sessions_from_store``.
    :func:`fold_session_summary` preserves whatever ``mtime`` the caller
    passes in via ``prev`` and does not set it itself; stamp it after
    persisting."""
    data: dict[str, Any]
    """Opaque SDK-owned summary state. Persist verbatim; do not interpret."""


class SessionListSubkeysKey(TypedDict):
    """Key argument to :meth:`SessionStore.list_subkeys` (no ``subpath``)."""

    project_key: str
    session_id: str


SessionStoreFlushMode = Literal["batched", "eager"]
"""Controls when transcript-mirror entries are flushed to a :class:`SessionStore`.

- ``"batched"`` (default): buffer entries and flush once per turn (on the
  ``result`` message) or when the pending buffer exceeds 500 entries / 1 MiB.
  Keeps adapter latency off the streaming hot path.
- ``"eager"``: trigger a background flush after every ``transcript_mirror``
  frame so ``SessionStore.append()`` sees entries in near real time. Appends
  are still serialized in enqueue order; a slow adapter will not stall the
  read loop but will see frames coalesced while it is busy.
"""


class SessionStore(Protocol):
    """Adapter for mirroring session transcripts to external storage.

    The subprocess still writes to local disk under ``CLAUDE_CONFIG_DIR``; the
    adapter receives a secondary copy.

    The SDK never deletes from your store unless you call
    ``delete_session_via_store()`` with :meth:`delete` implemented. Retention is
    the adapter's responsibility —
    implement TTL, object-storage lifecycle policies, or scheduled cleanup
    according to your compliance requirements (e.g. ZDR/HIPAA retention
    windows). Local-disk transcripts under ``CLAUDE_CONFIG_DIR`` are swept by
    the existing ``cleanupPeriodDays`` setting independently of this adapter.

    Only :meth:`append` and :meth:`load` are required. The remaining methods
    are optional: implementers may omit them, and call sites probe for their
    presence at runtime before invoking (the SDK never uses ``isinstance`` for
    this — a duck-typed adapter need not subclass ``SessionStore``). The
    default implementations on this Protocol raise :class:`NotImplementedError`
    so subclasses can inherit them as "absent" markers.
    """

    async def append(self, key: SessionKey, entries: list[SessionStoreEntry]) -> None:
        """Mirror a batch of transcript entries.

        Called AFTER the subprocess's local write succeeds — durability is
        already guaranteed locally.

        Batches arrive at ~100ms cadence during active turns. Entries are
        JSON-safe plain objects — one per line in the local JSONL file.

        Within a single process, persist entries in append-call order; across
        concurrent processes, order is by storage commit time, not call time.

        Most entries carry a stable ``uuid`` that adapters should treat as an
        idempotency key (upsert / ignore-duplicate). Entries without a
        ``uuid`` (e.g. titles, tags, mode markers) should be appended without
        dedup. Exceptions are logged and the subprocess continues unaffected
        — failed batches are retried (3 attempts total) with short backoff
        before being dropped and surfaced as a ``MirrorErrorMessage``;
        timeouts are not retried since the in-flight call may still land.
        """
        ...

    async def load(self, key: SessionKey) -> list[SessionStoreEntry] | None:
        """Load a full session for resume.

        During a store-backed resume, called in the SDK parent before subprocess
        spawn: once for an explicit ``resume`` session id; for
        ``continue_conversation``, once per candidate walked newest-first until
        a non-sidechain session loads; and once per subpath when
        :meth:`list_subkeys` is implemented. The result is materialized to a
        temporary JSONL file; the subprocess resumes from that file using its
        existing resume code. The store-reading helpers
        (``get_session_messages_from_store()``,
        ``get_subagent_messages_from_store()``, ``fork_session_via_store()``,
        and ``list_sessions_from_store()`` when :meth:`list_session_summaries`
        is unimplemented) call it as well.

        Return ``None`` for a key that was never written; adapters that cannot
        distinguish "never written" from "emptied" (e.g. Redis ``LRANGE``) may
        return ``None`` for both. Returned entries must be deep-equal to what
        was appended — byte-equal serialization is NOT required (e.g. Postgres
        ``JSONB`` may reorder object keys); the SDK never hashes or
        byte-compares entries.
        """
        ...

    async def list_sessions(self, project_key: str) -> list[SessionStoreListEntry]:
        """List sessions for a ``project_key``. Returns IDs + modification times.

        ``mtime`` is Unix epoch milliseconds; adapters without native
        modification time (e.g. Redis) must maintain their own index. Result
        order is unspecified — the SDK sorts by ``mtime`` descending.

        Optional — if unimplemented, ``list_sessions()`` with a session store
        raises.
        """
        raise NotImplementedError

    async def list_session_summaries(
        self, project_key: str
    ) -> list[SessionSummaryEntry]:
        """Return incrementally-maintained summaries for all sessions in one call.

        Stores should maintain these via :func:`fold_session_summary` inside
        :meth:`append`. Skip the fold for keys with a ``subpath`` — subagent
        transcripts must not contribute to the main session's summary.

        Like :meth:`list_sessions`, results are scoped to a single
        ``project_key`` and exclude ``subpath`` entries.

        Optional — if unimplemented, ``list_sessions_from_store()`` falls back
        to ``list_sessions()`` + per-session ``load()``.

        Note:
            Stores that maintain summaries inside ``append()`` MUST serialize
            sidecar writes if ``append()`` calls can race for the same session
            — e.g., wrap the read-fold-write in a transaction/CAS, or hold a
            per-session lock. The SDK's :func:`fold_session_summary` is pure;
            concurrency control is the store's responsibility.
        """
        raise NotImplementedError

    async def delete(self, key: SessionKey) -> None:
        """Delete a session.

        Deleting a main-transcript key (no ``subpath``) must cascade to all
        subkeys under that session so subagent transcripts aren't orphaned. A
        targeted delete with an explicit ``subpath`` removes only that one
        entry.

        Optional — if unimplemented, deletion is a no-op (appropriate for
        WORM/append-only backends like object storage).
        """
        raise NotImplementedError

    async def list_subkeys(self, key: SessionListSubkeysKey) -> list[str]:
        """List all subpath keys under a session (e.g. subagent transcripts).

        Used during resume to discover and materialize all subagent data.

        Optional — if unimplemented, resume only materializes the main
        transcript.
        """
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Session Listing Types
# ---------------------------------------------------------------------------


@dataclass
class SDKSessionInfo:
    """Session metadata returned by ``list_sessions()``.

    Contains only data extractable from stat + head/tail reads — no full
    JSONL parsing required.

    Attributes:
        session_id: Unique session identifier (UUID).
        summary: Display title for the session — custom title, auto-generated
            summary, or first prompt.
        last_modified: Last modified time in milliseconds since epoch.
        file_size: Session file size in bytes. Only populated for local
            JSONL storage; may be ``None`` for remote storage backends.
        custom_title: Session title — user-set custom title or AI-generated title.
        first_prompt: First meaningful user prompt in the session.
        git_branch: Git branch at the end of the session.
        cwd: Working directory for the session.
        tag: User-set session tag.
        created_at: Creation time in milliseconds since epoch, extracted
            from the first entry's ISO timestamp field. More reliable
            than stat().birthtime which is unsupported on some filesystems.
    """

    session_id: str
    summary: str
    last_modified: int
    file_size: int | None = None
    custom_title: str | None = None
    first_prompt: str | None = None
    git_branch: str | None = None
    cwd: str | None = None
    tag: str | None = None
    created_at: int | None = None


@dataclass
class SessionMessage:
    """A user or assistant message from a session transcript.

    Returned by ``get_session_messages()`` for reading historical session
    data. Fields match the SDK wire protocol types (SDKUserMessage /
    SDKAssistantMessage).

    Attributes:
        type: Message type — ``"user"`` or ``"assistant"``.
        uuid: Unique message identifier.
        session_id: ID of the session this message belongs to.
        message: Raw Anthropic API message dict (role, content, etc.).
        parent_tool_use_id: For messages returned by ``get_subagent_messages()``
            / ``get_subagent_messages_from_store()``, the id of the Agent
            ``tool_use`` block in the parent session that spawned the subagent
            (recovered from the subagent's metadata; ``None`` if that metadata
            is unavailable). Always ``None`` for top-level
            ``get_session_messages()`` / ``get_session_messages_from_store()``
            results.
        parent_agent_id: For subagent messages, the agent id of the subagent
            that spawned this subagent, or ``None`` if it was spawned by the
            main session (or the metadata is unavailable). Always ``None`` for
            top-level session messages.
    """

    type: Literal["user", "assistant"]
    uuid: str
    session_id: str
    message: Any
    parent_tool_use_id: str | None = None
    parent_agent_id: str | None = None


# Controls whether thinking text is returned summarized or omitted. Opus 4.7+
# defaults to "omitted" (signature-only); pass "summarized" to receive text.
ThinkingDisplay = Literal["summarized", "omitted"]


class ThinkingConfigAdaptive(TypedDict):
    type: Literal["adaptive"]
    display: NotRequired[ThinkingDisplay]


class ThinkingConfigEnabled(TypedDict):
    type: Literal["enabled"]
    budget_tokens: int
    display: NotRequired[ThinkingDisplay]


class ThinkingConfigDisabled(TypedDict):
    type: Literal["disabled"]


ThinkingConfig = ThinkingConfigAdaptive | ThinkingConfigEnabled | ThinkingConfigDisabled


class CanUseToolShadowedWarning(UserWarning):
    """can_use_tool is set but some tool calls are auto-approved before it runs.

    The TypeScript SDK reports the same condition as a process warning with code
    ``CLAUDE_SDK_CAN_USE_TOOL_SHADOWED``; suppress this one with
    ``warnings.filterwarnings("ignore", category=CanUseToolShadowedWarning)``.
    """


def _whole_tool_allowed(entry: str) -> str | None:
    """Return the tool an ``allowed_tools`` entry allows outright, else None.

    Mirrors the CLI's rule parser: an entry allows a whole tool when it has no
    ``(...)`` specifier (``"Read"``), or when the specifier is empty or a lone
    wildcard (``"Read()"``, ``"Read(*)"``). A real specifier (``"Bash(ls:*)"``)
    only allows matching invocations. Malformed entries fall back to the whole
    string as a tool name in the CLI, so they match nothing and are ignored.
    """
    if not entry.strip():
        return None
    open_index = entry.find("(")
    if open_index == -1:
        return entry
    if open_index == 0 or not entry.endswith(")"):
        return None
    return entry[:open_index] if entry[open_index + 1 : -1] in ("", "*") else None


def _get_can_use_tool_shadowed_warning(
    permission_mode: PermissionMode | None,
    allowed_tools: list[str],
) -> str | None:
    """Return the shadowing warning message for these options, or None."""
    if permission_mode == "bypassPermissions":
        return (
            "can_use_tool will not be invoked: permission_mode "
            "'bypassPermissions' auto-approves every tool call (except "
            "explicit deny rules) before the callback is consulted. To gate "
            "every tool call, use a PreToolUse hook instead."
        )
    # dict.fromkeys dedupes while preserving order: redundant configs like
    # ["Read", "Read()"] resolve to the same tool and must not report it twice.
    shadowed = list(
        dict.fromkeys(
            tool
            for entry in allowed_tools
            if (tool := _whole_tool_allowed(entry)) is not None
        )
    )
    if not shadowed:
        return None
    return (
        f"can_use_tool will not be invoked for: {', '.join(shadowed)}. "
        "An allowed_tools entry that allows a whole tool auto-approves it "
        "before the callback is consulted. To gate every tool call, use a "
        "PreToolUse hook; or narrow the entry so calls fall through to "
        "can_use_tool. Allow rules from settings files can also shadow the "
        "callback but are not visible here."
    )


def _warn_if_can_use_tool_shadowed(options: "ClaudeAgentOptions") -> None:
    """Warn if can_use_tool is shadowed. Called once per query construction.

    Advisory only (no raise): shadowing can be intentional, e.g. a callback
    used solely for tools outside allowed_tools.

    Emission is unconditional, but stacklevel=2 puts the warning registry in the
    SDK entry point that calls this, not in user code -- so under Python's
    default filter a given message is shown once per *process*, not once per
    calling module. Two unrelated callers with the same shadowed config together
    produce one warning, not one each. Distinct messages (naming different
    tools) are each shown once.
    """
    if options.can_use_tool is None:
        return
    # skills="all" makes the transport append a bare "Skill" to the effective
    # allowed_tools, so it shadows the callback just like a hand-written entry.
    # skills=[names] appends Skill(name) specifiers, which do not.
    allowed_tools = options.allowed_tools
    if options.skills == _SKILLS_ALL and "Skill" not in allowed_tools:
        allowed_tools = [*allowed_tools, "Skill"]
    message = _get_can_use_tool_shadowed_warning(options.permission_mode, allowed_tools)
    if message is not None:
        # stacklevel=2 attributes the warning to the SDK connect()/query()
        # internals that call this. The user's own call site sits at a
        # different, async-frame-dependent depth for each entry point, so
        # precise caller attribution isn't feasible here.
        warnings.warn(message, CanUseToolShadowedWarning, stacklevel=2)


def _hooks_to_internal_format(
    hooks: "dict[HookEvent, list[HookMatcher]]",
) -> dict[str, list[dict[str, Any]]]:
    """Convert ``ClaudeAgentOptions.hooks`` to the dict shape ``Query`` expects."""
    internal_hooks: dict[str, list[dict[str, Any]]] = {}
    for event, matchers in hooks.items():
        internal_hooks[event] = []
        for matcher in matchers:
            internal_matcher: dict[str, Any] = {
                "matcher": matcher.matcher if hasattr(matcher, "matcher") else None,
                "hooks": matcher.hooks if hasattr(matcher, "hooks") else [],
            }
            if hasattr(matcher, "timeout") and matcher.timeout is not None:
                internal_matcher["timeout"] = matcher.timeout
            if hasattr(matcher, "on_failure") and matcher.on_failure is not None:
                internal_matcher["on_failure"] = matcher.on_failure
            internal_hooks[event].append(internal_matcher)
    return internal_hooks


@dataclass
class ClaudeAgentOptions:
    """Query options for Claude SDK."""

    tools: list[str] | ToolsPreset | None = None
    """Specify the base set of available built-in tools.

    - ``list[str]`` — Specific tool names (e.g. ``["Bash", "Read", "Edit"]``).
    - ``[]`` (empty list) — Disable all built-in tools.
    - ``{"type": "preset", "preset": "claude_code"}`` — Use all default Claude Code tools.

    To skip the permission prompt for some tools, use ``allowed_tools``.
    """

    allowed_tools: list[str] = field(default_factory=list)
    """Tool names that are auto-allowed without prompting for permission.

    These tools execute automatically without asking the user for approval.
    To restrict which tools are available at all, use ``tools``.

    Passing ``"Skill"`` here is deprecated. Use the :attr:`skills` option
    instead, which configures everything needed (including allowing the
    ``Skill`` tool).
    """

    system_prompt: (
        str | SystemPromptPreset | SystemPromptCustom | SystemPromptFile | None
    ) = None
    """System prompt configuration.

    - ``str`` — Use a custom system prompt.
    - ``{"type": "preset", "preset": "claude_code"}`` — Use Claude Code's default
      system prompt.
    - ``{"type": "preset", "preset": "claude_code", "append": "..."}`` — Default
      prompt with appended instructions.
    - ``{"type": "custom", "prompt": "..."}`` — Same as ``str``; this form can
      also set ``snapshot`` (see :class:`SystemPromptCustom`).
    """

    mcp_servers: dict[str, McpServerConfig] | str | Path = field(default_factory=dict)
    """MCP (Model Context Protocol) server configurations.

    Keys are server names, values are server configurations. May also be a path
    to an MCP config JSON file or an inline JSON string; either is passed as-is
    to the ``--mcp-config`` CLI flag.
    """

    strict_mcp_config: bool = False
    """When ``True``, only use MCP servers passed via :attr:`mcp_servers`,
    ignoring all other MCP configurations the CLI would otherwise load (e.g.
    project ``.mcp.json``, user/global settings, plugin-provided servers).
    Maps to the CLI's ``--strict-mcp-config`` flag and matches the TypeScript
    SDK's ``strictMcpConfig`` option."""

    permission_mode: PermissionMode | None = None
    """Permission mode for the session.

    - ``"default"`` — Standard permission behavior; prompts for dangerous operations.
    - ``"acceptEdits"`` — Auto-accept file edit operations.
    - ``"bypassPermissions"`` — Bypass all permission checks.
    - ``"plan"`` — Planning mode, no execution of tools.
    - ``"dontAsk"`` — Don't prompt for permissions; deny if not pre-approved.
    - ``"auto"`` — A model classifier approves or denies each tool call.
    """

    continue_conversation: bool = False
    """Continue the most recent conversation in the current directory instead of
    starting a new one. Mutually exclusive with ``resume``."""

    resume: str | None = None
    """Session ID to resume. Loads the conversation history from the specified session."""

    session_id: str | None = None
    """Use a specific session ID for the conversation instead of an auto-generated one.

    Must be a valid UUID. Cannot be used with ``continue_conversation`` or
    ``resume`` unless ``fork_session`` is also set.
    """

    max_turns: int | None = None
    """Maximum number of conversation turns before the query stops.

    A turn consists of a user message and assistant response.
    """

    max_budget_usd: float | None = None
    """Maximum budget in USD for the query.

    The query will stop if this budget is exceeded, returning an
    ``error_max_budget_usd`` result.
    """

    disallowed_tools: list[str] = field(default_factory=list)
    """Tool names that are disallowed.

    These tools are removed from the model's context and cannot be used, even
    if they would otherwise be allowed.
    """

    model: str | None = None
    """Claude model to use. Defaults to the CLI default model.

    Examples: ``"claude-sonnet-5"``, ``"claude-opus-5"``.
    """

    fallback_model: str | None = None
    """Fallback model to use if the primary model fails or is unavailable."""

    betas: list[SdkBeta] = field(default_factory=list)
    """Enable beta features.

    Currently supported:

    - ``"context-1m-2025-08-07"`` — Enable 1M token context window (Sonnet 4/4.5 only).

    See https://docs.anthropic.com/en/api/beta-headers.
    """

    permission_prompt_tool_name: str | None = None
    """MCP tool name to use for permission prompts.

    When set, permission requests are routed through this MCP tool instead of
    the default handler.
    """

    cwd: str | Path | None = None
    """Current working directory for the session. Defaults to the process cwd."""

    cli_path: str | Path | None = None
    """Path to the Claude Code CLI executable.

    Uses the bundled executable if not specified.
    """

    settings: str | None = None
    """Path to an additional settings JSON file to load, or an inline JSON string.

    Without ``sandbox``, the value is passed as-is to the ``--settings`` CLI
    flag (a relative path that begins with "-" is passed as "./<path>", the
    same file). When ``sandbox`` is also set, the settings are merged with the sandbox
    settings and passed as one JSON string: an inline string is parsed
    directly, and a path is read from disk, relative to ``cwd`` when ``cwd`` is
    set. Settings that cannot be loaded raise ``CLIConnectionError``.

    These are loaded into the "flag settings" layer, which has the highest
    priority among user-controlled settings.
    """

    add_dirs: list[str | Path] = field(default_factory=list)
    """Additional directories Claude can access beyond the current working directory.

    Paths should be absolute.
    """

    env: dict[str, str] = field(default_factory=dict)
    """Environment variables to pass to the Claude Code subprocess.

    Merged over the parent process's environment: entries here override
    inherited values, and ``CLAUDECODE`` is dropped from the inherited set.
    The transport sets ``CLAUDE_CODE_ENTRYPOINT`` (overridable here) and
    ``CLAUDE_AGENT_SDK_VERSION`` (not overridable), plus ``PWD`` when ``cwd``
    is set, ``CLAUDE_CODE_ENABLE_SDK_FILE_CHECKPOINTING`` when
    ``enable_file_checkpointing`` is set, W3C trace context from an active
    OpenTelemetry span, and ``CLAUDE_AGENT_SDK_DERIVED_CLIENT_APP`` (not
    overridable; see ``client_app``).

    SDK consumers can identify their app/library in the User-Agent header by
    setting ``CLAUDE_AGENT_SDK_CLIENT_APP`` (e.g. ``"my-app/1.0.0"``). The
    ``client_app`` option sets this variable for you and wins over a value here.
    """

    extra_args: dict[str, str | None] = field(default_factory=dict)
    """Additional CLI arguments to pass to Claude Code.

    Keys are argument names (without ``--``), values are argument values. Use
    ``None`` for boolean flags.
    """

    max_buffer_size: int | None = None
    """Maximum bytes to buffer when reading the CLI subprocess stdout."""

    debug_stderr: Any = sys.stderr
    """Deprecated and no longer read by the transport. Use the ``stderr`` callback."""

    stderr: Callable[[str], None] | None = None
    """Callback for stderr output from the Claude Code subprocess.

    Useful for debugging and logging.
    """

    can_use_tool: CanUseTool | None = None
    """Custom permission handler for tool calls that would otherwise prompt the user.

    Invoked when the CLI's permission rules evaluate to "ask" for a tool call —
    it is the SDK replacement for the interactive permission prompt. It is *not*
    invoked for tool calls already permitted by ``allowed_tools``,
    ``permission_mode`` (e.g. ``"acceptEdits"`` / ``"bypassPermissions"``), or
    ``permissions.allow`` rules in settings, since those never reach a prompt.
    A :class:`CanUseToolShadowedWarning` is emitted when the client connects
    (or the query starts) if this callback is set alongside options that
    visibly shadow it (``allowed_tools`` entries that allow a whole tool, such
    as ``"Read"``, ``"Read()"`` or ``"Read(*)"``, or
    ``permission_mode="bypassPermissions"``).
    To observe or gate *every* tool call regardless of permission rules, use a
    ``PreToolUse`` hook via ``hooks`` instead — but note that a ``PreToolUse``
    hook returning an *allow* decision also skips this callback.
    """

    hooks: dict[HookEvent, list[HookMatcher]] | None = None
    """Hook callbacks for responding to various events during execution.

    Hooks can modify behavior, add context, or implement custom logic. See
    https://docs.anthropic.com/en/docs/claude-code/hooks.

    **Dispatch order:** multiple matchers registered on the same event are
    dispatched **concurrently** by the CLI — all ``hook_callback`` control
    requests for a given event fire in parallel, not sequentially. Design
    each hook to be independent; do not rely on one completing before
    another starts.
    """

    user: str | None = None
    """Optional user identifier associated with the session."""

    include_partial_messages: bool = False
    """Include partial/streaming message events in the output.

    When true, :class:`StreamEvent` messages are emitted during streaming, one
    per API stream event.
    """

    include_hook_events: bool = False
    """Include hook lifecycle events in the message stream.

    When true, the CLI emits hook events (PreToolUse, PostToolUse, Stop,
    etc.) as ``HookEventMessage`` objects in the message stream. The
    ``SessionStart`` and ``Setup`` hook events are emitted regardless of this
    setting. Matches the TypeScript SDK's ``includeHookEvents``.
    """

    forward_subagent_text: bool = False
    """Forward subagent text and thinking blocks as messages in the stream.

    By default only ``tool_use`` / ``tool_result`` blocks from subagents
    (spawned via the Agent tool) are emitted, as ``AssistantMessage`` /
    ``UserMessage`` objects whose ``parent_tool_use_id`` is the spawning
    Agent ``tool_use`` id — enough for a progress heartbeat. When true, the
    subagent's text and thinking blocks are forwarded the same way, so
    consumers can render the full nested transcript. Matches the TypeScript
    SDK's ``forwardSubagentText``.
    """

    verbatim_prompts: bool = False
    """Deliver every prompt to Claude as written.

    When true, every user message the SDK sends (a string prompt or a message
    from a streamed prompt, including those passed to
    ``ClaudeSDKClient.query()``) is marked ``client_composed``. Claude Code
    then delivers the text exactly as given: no ``@path`` file-mention
    expansion and no slash-command dispatch. Use this when the prompt text is
    assembled from content the end user did not type (prior turns, tool
    results, third-party text), so an ``@/absolute/path`` inside it cannot make
    Claude Code read a local file.

    While this option is on there is no per-message opt-out: any
    ``client_composed`` value on a streamed message is overwritten. For
    per-turn control, leave the option off and set ``"client_composed": True``
    on individual streamed messages instead.

    On current Claude Code versions a turn delivered this way also skips the
    turn-start attachment pass as a whole: ``@server:resource`` MCP mentions are
    not expanded either, and the prompt is sent without the context Claude Code
    normally attaches alongside it (nested ``CLAUDE.md`` and rules files, skill
    and tool listings, and other per-turn reminders). The pass Claude Code runs
    between tool calls is unaffected, so most of that context arrives after the
    turn's first tool call rather than with the prompt.

    Requires Claude Code 2.1.248 or later; older versions ignore the field, so
    prompts are still expanded there. The SDK logs a warning when it connects to
    an older CLI with this option on. The option is read when the session starts.
    """

    wait_for_background_agents: bool = False
    """Make ``ClaudeSDKClient.receive_response()`` wait for background sub-agents.

    By default ``receive_response()`` stops at the first ``ResultMessage``.
    A sub-agent Claude started in the background can still be running then.
    When it finishes, Claude runs a turn of its own to handle the result, and
    that turn's messages wait for the next read. If the app calls
    ``disconnect()`` while the sub-agent is still running, the sub-agent is
    stopped and its work is lost.

    When true, ``receive_response()`` keeps yielding messages, including
    those later turns' ``ResultMessage`` objects, until Claude reports that
    it is idle. The wait ends early if you send another prompt after the
    answer to yours has arrived. It has no time limit while a background
    sub-agent or workflow that the SDK saw start is still running. Anything
    else that keeps Claude busy between turns ends the wait once
    ``CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS`` passes with no new turn
    starting: milliseconds, read from ``env`` and then the process
    environment, 10 minutes by default, ``0`` for no limit. That clock stops
    while Claude waits for your ``can_use_tool`` callback to answer a
    permission request.

    This does not wait for a background shell command (``Bash`` with
    ``run_in_background``): Claude Code does not count one as keeping it
    busy. It needs Claude Code 2.1.284 or later (the bundled version
    qualifies), and has no effect if ``CLAUDE_CODE_BG_TASKS_REPORT_RUNNING=0``
    or ``CLAUDE_CODE_SDK_READS_SESSION_STATE=0`` is set; ``receive_response()``
    then stops at the first result as before. To match results to prompts,
    every prompt is sent with a ``uuid`` (a non-empty string ``uuid`` you set
    is kept). ``query()`` ignores this option. The option is read when the
    session starts.
    """

    fork_session: bool = False
    """When true, resumed sessions fork to a new session ID rather than
    continuing the previous session. Use with ``resume``."""

    resume_session_at: str | None = None
    """When resuming, only load the conversation up to and including the
    message with this UUID. Use with ``resume`` (and usually ``fork_session``)
    to branch from an earlier point in the conversation.

    Accepts any transcript-entry UUID — typically an ``AssistantMessage.uuid``
    observed live, or a ``SessionMessage.uuid`` from
    :func:`get_session_messages`. See ``resume_drops_turn`` for guidance on
    choosing the fork point. For an offline copy truncated at a message
    (without resuming), see :func:`fork_session`.
    """

    resume_drops_turn: str | None = None
    """With ``resume_session_at``: the UUID of the user prompt whose turn this
    truncating resume intends to discard.

    When set, the CLI validates at load time that every transcript entry after
    the ``resume_session_at`` point is attributable to that turn, and refuses
    the resume otherwise — e.g. when the discarded range contains a queued
    user message or task notification the session absorbed mid-turn that the
    caller had not yet observed. A refusal surfaces as an exception raised
    from :func:`query` / :class:`ClaudeSDKClient` (currently a
    ``ProcessError``) whose message contains
    ``Resume rejected by --resume-drops-turn:`` — match on that text. Treat it
    as deterministic: clear the pending fork target and resume plainly rather
    than retrying the same request. Leave unset to keep the unvalidated
    truncation behavior.

    Rule of thumb: set ``resume_session_at`` to the *last* transcript entry of
    the turn you are keeping (whatever its type), and ``resume_drops_turn`` to
    the prompt UUID of the turn immediately after it (e.g. the next
    ``SessionMessage`` of ``type == "user"`` from :func:`get_session_messages`,
    or the ``uuid`` you supplied on a streamed user message). Note that with
    structured output (``output_format``) or end-turn MCP tools, a kept turn
    ends on entries *after* its last assistant message, so forking at the
    assistant UUID is refused by design.
    """

    agents: dict[str, AgentDefinition] | None = None
    """Programmatically define custom subagents invokable via the Agent tool.

    Keys are agent names, values are agent definitions.
    """

    setting_sources: list[SettingSource] | None = None
    """Control which filesystem settings to load.

    - ``"user"`` — Global user settings (``~/.claude/settings.json``).
    - ``"project"`` — Project settings (``.claude/settings.json``).
    - ``"local"`` — Local settings (``.claude/settings.local.json``).

    When ``None``, all sources are loaded (matches CLI defaults). Pass ``[]``
    to disable filesystem settings (SDK isolation mode), for example when
    ``cwd`` may be untrusted: project settings can run hooks. Must include
    ``"project"`` to load CLAUDE.md files.
    """

    skills: list[str] | Literal["all"] | None = None
    """Skills to enable for the main session.

    This is the single place to turn skills on; you do not need to add
    ``"Skill"`` to ``allowed_tools`` or set ``setting_sources`` yourself — the
    SDK does both when this is set.

    - ``None`` (default): no SDK auto-configuration. The CLI's own defaults
      still apply, so this is **not** "skills off" — to suppress every skill
      from the listing, use ``[]``.
    - ``"all"``: enable every discovered skill.
    - ``list[str]``: enable only the listed skills. Names match the SKILL.md
      ``name`` / directory name, or ``plugin:skill`` for plugin-qualified skills.
      Names must be exact: wildcards, delimiters, and surrounding whitespace
      raise at ``connect()``.

    This is a **context filter**, not a sandbox: unlisted skills are hidden
    from the model's listing and rejected by the Skill tool, but their files
    remain on disk and are reachable via Read/Bash. Do not store secrets in
    skill files.
    """

    sandbox: SandboxSettings | None = None
    """Sandbox settings for command execution isolation.

    When enabled, Bash commands run in a sandbox that limits what they can
    read, write and reach; the ``filesystem``, ``network`` and
    ``credentials`` keys set those limits. Claude Code's own tools, such as
    Read, Edit and WebFetch, follow permission rules instead. See
    :class:`SandboxSettings`.

    When ``settings`` also has a ``sandbox`` block, this option is merged
    over it key by key: a key set here replaces the value from ``settings``,
    and keys left out or set to ``None`` keep it. The lists
    ``filesystem.denyRead``, ``filesystem.denyWrite``,
    ``network.deniedDomains``, ``credentials.files`` and
    ``credentials.envVars`` are combined instead, and ``ripgrep`` and
    ``network.tlsTerminate`` are replaced whole. Some values from
    ``settings`` are dropped when this option would otherwise lose its
    effect: ``filesystem.disabled: true``, when this option sets
    ``filesystem``, any ``credentials.files`` entry or
    ``credentials.preset: "standard"``, but not
    ``filesystem.disabled``; a ``filesystem.allowRead`` path at or
    inside one in this option's ``filesystem.denyRead``, unless this option
    sets ``allowRead``; and ``network.httpProxyPort`` or
    ``network.socksProxyPort``, when this option sets
    ``network.allowedDomains`` (even an empty list), a non-empty
    ``network.deniedDomains`` or ``network.strictAllowlist: true``, but
    not that port. To keep a dropped ``allowRead`` path readable, list it in
    this option's ``allowRead``. A wildcard entry is also dropped if it could
    match something there, except a trailing ``/**``, which counts as the
    folder. Links are not followed, and wildcards in ``denyRead`` are not
    expanded.

    With this option set, ``extra_args["settings"]`` is used in place of
    ``settings`` when ``settings`` is unset, and is never sent as a second
    ``--settings`` flag, which would replace the merged value.

    When the settings come from a file, that file is added to
    ``filesystem.denyWrite`` and gets an Edit ask rule, unless the options or the
    file start the session in ``bypassPermissions`` mode. The file's relative
    sandbox paths, and its ``Read(/path)`` and ``Edit(/path)`` rules, start from
    the file's folder. Those that allow access are dropped when this option lists
    any ``filesystem.denyRead`` path.

    See https://docs.anthropic.com/en/docs/claude-code/settings#sandbox-settings.
    """

    plugins: list[SdkPluginConfig] = field(default_factory=list)
    """Load plugins for this session.

    Plugins provide custom commands, agents, skills, and hooks that extend
    Claude Code's capabilities. Currently only local plugins are supported.
    """

    max_thinking_tokens: int | None = None
    """Maximum tokens the model may use for its thinking/reasoning process.

    Deprecated. Use ``thinking`` instead: ``thinking={"type": "adaptive"}``,
    ``thinking={"type": "enabled", "budget_tokens": N}``, or
    ``thinking={"type": "disabled"}``. On newer models, this value is treated
    as on/off (0 = disabled, any other value = adaptive).
    """

    thinking: ThinkingConfig | None = None
    """Controls Claude's thinking/reasoning behavior.

    - ``{"type": "adaptive"}`` — Claude decides when and how much to think
      (Opus 4.6+). Default for models that support it.
    - ``{"type": "enabled", "budget_tokens": N}`` — Fixed thinking token budget
      (older models).
    - ``{"type": "disabled"}`` — No extended thinking.

    When set, takes precedence over the deprecated ``max_thinking_tokens``.
    See https://docs.anthropic.com/en/docs/build-with-claude/adaptive-thinking.
    """

    effort: EffortLevel | None = None
    """Controls how much effort Claude puts into its response.

    Works with adaptive thinking to guide thinking depth.

    - ``"low"`` — Minimal thinking, fastest responses.
    - ``"medium"`` — Moderate thinking.
    - ``"high"`` — Deep reasoning (default).
    - ``"xhigh"`` — Extended reasoning depth (Opus 4.7 only; falls back to
      ``"high"`` on other models).
    - ``"max"`` — Maximum effort.

    See https://docs.anthropic.com/en/docs/build-with-claude/effort.
    """

    output_format: dict[str, Any] | None = None
    """Output format configuration for structured responses.

    When specified, the agent returns structured data matching the schema.
    Matches the Messages API structure, e.g.
    ``{"type": "json_schema", "schema": {"type": "object", "properties": {...}}}``.
    """

    enable_file_checkpointing: bool = False
    """Enable file checkpointing to track file changes during the session.

    When enabled, files can be rewound to their state at any user message
    using ``ClaudeSDKClient.rewind_files()``. File checkpointing creates
    backups of files before they are modified so they can be restored later.
    """

    session_store: SessionStore | None = None
    """Mirror session transcripts to an external store.

    When set, every transcript line written locally is also passed to
    ``session_store.append()``, and ``resume`` can materialize from the store
    when the local file is absent.
    """

    session_store_flush: SessionStoreFlushMode = "batched"
    """When to flush mirrored transcript entries to ``session_store``.

    ``"batched"`` (default) coalesces entries and flushes once per turn or when
    the buffer exceeds 500 entries / 1 MiB. ``"eager"`` triggers a background
    flush after every frame for near-real-time delivery (each flush still runs
    off the read loop, so a slow adapter does not stall message streaming).
    Ignored when ``session_store`` is ``None``.
    """

    load_timeout_ms: int = 60_000
    """Timeout for each ``session_store.load()`` / ``list_subkeys()`` call during
    resume materialization, in milliseconds.

    If the adapter doesn't settle within this window the query fails with a
    clear error instead of hanging the iterator forever. A value of 0 means
    immediate timeout; use a large value to effectively disable.
    """

    task_budget: TaskBudget | None = None
    """API-side task budget in tokens.

    When set, the model is made aware of its remaining token budget so it can
    pace tool use and wrap up before the limit. Sent as
    ``output_config.task_budget`` with the ``task-budgets-2026-03-13`` beta
    header.
    """

    client_app: str | None = None
    """Your app/library identifier (e.g. ``"my-app/1.0.0"``), sent on requests
    to the API. Sets ``CLAUDE_AGENT_SDK_CLIENT_APP`` for the Claude Code
    subprocess. The value must be valid in an HTTP header: a character above
    U+00FF stops every request.

    When neither this nor ``CLAUDE_AGENT_SDK_CLIENT_APP`` is set, sessions signed
    in with a Claude subscription send the name and version of the installed
    distribution behind ``python -m <package>``, if it depends on this SDK. API
    key, Bedrock, Vertex and Foundry sessions do not, and neither does a session
    with telemetry turned off. Pass an empty string to send no identifier. No
    released Claude Code qualifies yet: nothing is derived for a version that does
    not keep the value from shell commands, hooks and MCP and LSP servers, or for
    a CLI other than the bundled one, whose version is unknown until it starts.
    """

    ask_when_auto_mode_cannot_check: bool = False
    """Ask ``can_use_tool`` about tool calls that auto mode cannot check.

    Where auto mode's safety check isn't available, such as behind a gateway
    that drops it, the CLI refuses the calls that need it. When true, it sends
    them to ``can_use_tool`` instead, with
    ``ToolPermissionContext.auto_mode_unchecked`` set.

    Turn this on only if a person answers ``can_use_tool``: a callback that
    allows everything would run those calls with no check. Calls stay refused
    when the check fails or times out, and under auto mode deny rules. Has no
    effect without ``can_use_tool``. Matches the TypeScript SDK's
    ``askWhenAutoModeCannotCheck``.

    Requires Claude Code 2.1.339 or later; older versions ignore the field and
    keep refusing the calls.
    """


# SDK Control Protocol
class SDKControlInterruptRequest(TypedDict):
    subtype: Literal["interrupt"]


class SDKControlPermissionRequest(TypedDict):
    subtype: Literal["can_use_tool"]
    tool_name: str
    input: dict[str, Any]
    permission_suggestions: list[dict[str, Any]] | None
    blocked_path: str | None
    decision_reason: NotRequired[str]
    title: NotRequired[str]
    display_name: NotRequired[str]
    description: NotRequired[str]
    auto_mode_unchecked: NotRequired[bool]
    tool_use_id: str
    agent_id: NotRequired[str]


class SDKControlInitializeRequest(TypedDict):
    subtype: Literal["initialize"]
    hooks: dict[HookEvent, Any] | None
    agents: NotRequired[dict[str, dict[str, Any]]]
    excludeDynamicSections: NotRequired[bool]
    systemPromptSnapshot: NotRequired[bool]
    skills: NotRequired[list[str]]
    forwardSubagentText: NotRequired[bool]
    askWhenAutoModeCannotCheck: NotRequired[bool]


class SDKControlSetPermissionModeRequest(TypedDict):
    subtype: Literal["set_permission_mode"]
    mode: PermissionMode


class SDKControlSetPermissionModeResponse(TypedDict):
    """What ``ClaudeSDKClient.set_permission_mode()`` returns."""

    mode: PermissionMode


class SDKHookCallbackRequest(TypedDict):
    subtype: Literal["hook_callback"]
    callback_id: str
    input: Any
    tool_use_id: str | None


class SDKControlMcpMessageRequest(TypedDict):
    subtype: Literal["mcp_message"]
    server_name: str
    message: Any


class SDKControlRewindFilesRequest(TypedDict):
    subtype: Literal["rewind_files"]
    user_message_id: str


class SDKControlMcpReconnectRequest(TypedDict):
    """Reconnects a disconnected or failed MCP server."""

    subtype: Literal["mcp_reconnect"]
    # Note: wire protocol uses camelCase for this field
    serverName: str


class SDKControlMcpToggleRequest(TypedDict):
    """Enables or disables an MCP server."""

    subtype: Literal["mcp_toggle"]
    # Note: wire protocol uses camelCase for this field
    serverName: str
    enabled: bool


class SDKControlStopTaskRequest(TypedDict):
    subtype: Literal["stop_task"]
    task_id: str


class SDKControlRequest(TypedDict):
    type: Literal["control_request"]
    request_id: str
    request: (
        SDKControlInterruptRequest
        | SDKControlPermissionRequest
        | SDKControlInitializeRequest
        | SDKControlSetPermissionModeRequest
        | SDKHookCallbackRequest
        | SDKControlMcpMessageRequest
        | SDKControlRewindFilesRequest
        | SDKControlMcpReconnectRequest
        | SDKControlMcpToggleRequest
        | SDKControlStopTaskRequest
    )


class ControlResponse(TypedDict):
    subtype: Literal["success"]
    request_id: str
    response: dict[str, Any] | None


class ControlErrorResponse(TypedDict):
    subtype: Literal["error"]
    request_id: str
    error: str


class SDKControlResponse(TypedDict):
    type: Literal["control_response"]
    response: ControlResponse | ControlErrorResponse
