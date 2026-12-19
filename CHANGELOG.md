# Changelog

## 0.2.194

### New Features

- **`wait_for_background_agents` option**: When enabled, `receive_response()` keeps reading after a `ResultMessage` while background sub-agents are still running, yielding their results as they finish. Without it, background work started by Claude could be silently lost on `disconnect()`. The SDK now also logs a warning when it has to stop a CLI that is still running (#1620)
- **`ask_when_auto_mode_cannot_check` option**: In auto permission mode, when the CLI cannot reach the safety check, tool calls that need it are refused. With this option on, those calls go to `can_use_tool` instead, with `context.auto_mode_unchecked` set to `True`, so a person can decide. Off by default (#1626)

### Bug Fixes

- **Fixed `ClosedResourceError` on disconnect during message loop**: Calling `disconnect()` while a `receive_response()` or `receive_messages()` loop is handling a message no longer raises `anyio.ClosedResourceError`. The loop now ends cleanly in every case (#1635)

### Internal/Other Changes

- Updated bundled Claude CLI from 2.1.345 to 2.1.347

## 0.2.178

### Bug Fixes

- **Sandbox fail-closed default**: When `sandbox={"enabled": True}` is set without an explicit `failIfUnavailable`, the transport now injects `failIfUnavailable: true` so a missing sandbox backend cannot silently run unsandboxed. Set `failIfUnavailable: False` to keep graceful degradation. Matches TypeScript SDK 0.2.91.

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.318

## 0.2.177

### New Features

- **`on_failure` option for `HookMatcher`**: Control what happens when a hook callback fails. Set `on_failure="block"` to block the action when a callback raises, returns `None`, or returns a value the CLI rejects. Defaults to `"continue"` (treat failure as no decision). Requires a CLI version that supports this option; connecting to an older CLI with `on_failure="block"` raises `CLIConnectionError` (#1460)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.317
- Tests: e2e tests now accept either `Bash` or `PowerShell` tool in shell-dependent tests, fixing intermittent failures on Windows (#1467)

## 0.2.176

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.316

## 0.2.175

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.314
- CI: raised PyPI project size limit guard from 50 GiB to 150 GiB to match the new quota granted by PyPI (#1455)

## 0.2.174

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.310

## 0.2.173

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.309

## 0.2.172

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.308

## 0.2.171

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.307

## 0.2.170

### Bug Fixes

- **Fixed parallel tool calls missing from session messages**: `get_session_messages` and `get_session_messages_from_store` now return every tool call and result from turns that ran tools in parallel. Previously only one branch of the forked transcript was followed, dropping some calls and results (#1422)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.306
- CI: release uploads to PyPI now use trusted publishing (GitHub OIDC) instead of a long-lived API token (#1418)

## 0.2.169

### Documentation

- Clarified that `include_hook_events` does not suppress `SessionStart` and `Setup` hook events, which the CLI emits regardless of the setting (#1336)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.305
- CI: hash-pinned the release build tools (`build`, `twine`, `wheel`, `hatchling`) so a tampered or unexpected download stops the job (#1415)

## 0.2.168

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.301

## 0.2.167

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.300

## 0.2.166

### New Features

- **Hook-specific output types**: Added typed output classes and missing input fields for hooks, giving hook implementations precise type information instead of untyped dicts (#1331)
- **`SystemInitData` TypedDict**: The init system message payload is now fully typed via `SystemInitData`, along with nested types `SystemInitMcpServer`, `SystemInitPlugin`, `SystemInitPluginError`, and `FastModeState`/`FastModeDisabledReason` literals. Use `cast(SystemInitData, msg.data)` to access typed fields like `capabilities`, `model`, `mcp_servers`, and more (#1332)

### Bug Fixes

- **Fixed `SandboxSettings.ignoreViolations` type**: Changed from a `TypedDict` with `file`/`network` keys to `dict[str, list[str]]` to match the CLI's actual schema — a map from command-pattern substring to violation-text substrings. The old type caused `"file"` and `"network"` to be interpreted as command patterns, and strict type checkers rejected the correct `{"*": [...]}` shape (#1380)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.299

## 0.2.165

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.294
- CI: alert Slack when a release is blocked or fails (#1368)

## 0.2.164

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.292
- CI: security hardening for GitHub Actions workflows that call Claude — egress-firewall runner, network allow list, auto permission mode, and a check workflow to enforce them (#1329)
- CI: raised PyPI per-file limit guard to 250 MiB to match the updated project limit (#1366)
- Tests: fixed thinking-deltas e2e test for CLI 2.1.287+ by using explicit thinking display options (#1367)

## 0.2.163

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.286
- CI: pinned the model for issue triage to fix failures caused by the CLI's new default model (#1328)

## 0.2.162

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.285

## 0.2.161

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.284

## 0.2.160

### Bug Fixes

- **Fixed follow-up turns failing after background subagents**: When using `query()` with hooks, `can_use_tool`, or SDK MCP servers, stdin was closed too early if a subagent finished just before the turn's result arrived. Follow-up turns would then fail with "Stream closed" and the model would report the tool as refused. The SDK now listens for the CLI's `session_state_changed` messages and keeps stdin open until the CLI reports `idle`, matching the TypeScript SDK's behavior. A bounded wait ceiling (configurable via `CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS`, default 10 minutes) prevents indefinite hangs. Older CLIs without state events fall back to the previous close-at-first-result behavior. (#1190, #1279)

### Documentation

- Aligned docstrings with the code and fixed docstring formatting (#1293)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.283
- CI: skip wheels over PyPI's per-file limit instead of failing the release (#1309)

## 0.2.159

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.281
- Pinned default model for e2e tests to `claude-opus-5` to work around CI failures with the CLI's new default model (#1287)

## 0.2.158

### New Features

- **`verbatim_prompts` option**: Added `ClaudeAgentOptions.verbatim_prompts` (default `False`). When `True`, user messages are delivered to the CLI exactly as written — no `@path` file expansion and no slash-command dispatch. This prevents untrusted text inlined into prompts from triggering unintended file reads or command execution. Works with `query()`, `ClaudeSDKClient.connect()`, and `ClaudeSDKClient.query()` for both string and async-iterable prompts. Requires CLI 2.1.248+; a warning is logged on older CLIs. (#1269)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.280
- CI improvements: recompressed wheels and raised the PyPI pre-flight threshold (#1283)

## 0.2.156

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.276

## 0.2.155

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.275

## 0.2.154

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.274

## 0.2.153

### New Features

- **`snapshot` option for system prompts**: Added a `snapshot` field to `SystemPromptPreset` and a new `SystemPromptCustom` typed dict. When `snapshot` is True, the session keeps the system prompt recorded on its first request, improving prompt-caching behavior across resumed sessions. When False, the prompt is rebuilt on every request, useful for iterating on `append` text. Requires CLI 2.1.257+ (#1268)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.273

## 0.2.152

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.259

## 0.2.151

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.258

## 0.2.150

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.257

## 0.2.149

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.252

## 0.2.148

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.251

## 0.2.147

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.250

## 0.2.146

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.248

## 0.2.145

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.247

## 0.2.144

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.246

## 0.2.143

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.238

## 0.2.142

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.237

## 0.2.141

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.236

## 0.2.140

### New Features

- **MCP 2.x support for in-process SDK MCP servers**: The SDK now supports `mcp` 2.x alongside 1.x (dependency widened to `mcp>=1.23.0,<3.0.0`). In-process servers are served over mcp's own in-memory transport instead of hand-rolled JSON-RPC dispatch, so hand-built `mcp.server.Server` instances now work at full fidelity — resources, prompts, and all result content types reach the CLI verbatim. Tool cancellation on interrupt is supported on mcp 2.x. `claude_agent_sdk.ToolAnnotations` accepts both camelCase and snake_case hint names on every mcp version (#1218)
- **`forward_subagent_text` option**: New `forward_subagent_text` boolean on `ClaudeAgentOptions` forwards a subagent's text and thinking blocks as messages in the stream, so consumers can render the full nested transcript. Matches the TypeScript SDK's `forwardSubagentText` (#1206)
- **`ResultError` exception with structured error payload**: When the CLI exits after a terminal error result, the SDK now raises `ResultError` (a subclass of `ProcessError`) instead of a bare "exit code 1" error. Carries `subtype`, `errors`, `result`, `api_error_status`, `terminal_reason`, `session_id`, and the raw `data` dict so callers can branch on failure reason without string matching. New exported types: `ResultError` (#1205)
- **`can_use_tool` callback support for `query()` and string prompts**: The `can_use_tool` permission callback now works with string prompts (not just `ClaudeSDKClient`), and stdin is kept open so the CLI can send permission requests over the control protocol (#1204)

### Bug Fixes

- **Recover `parent_tool_use_id` when reading subagent transcripts**: `get_subagent_messages()` and `get_subagent_messages_from_store()` now recover the `parent_tool_use_id` from the subagent's metadata, linking each subagent's messages to the Agent `tool_use` block in the parent session. `SessionMessage` also gains a `parent_agent_id` field for the spawning agent's id (#1207)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.235

## 0.2.139

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.233

## 0.2.138

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.232

## 0.2.137

### New Features

- **`ConversationResetMessage` for conversation reset events**: The SDK now surfaces the CLI's `conversation_reset` frame as a `ConversationResetMessage` dataclass, letting applications detect when a `/clear` or other transcript-discarding flow resets the conversation mid-session. Includes `new_conversation_id`, `uuid`, and `session_id` fields. This widens the `Message` union — code that exhaustively matches with `assert_never` will need updating (#1196)
- **Message origin on `UserMessage` and `ResultMessage`**: New `origin: MessageOrigin | None` field on `UserMessage` and `ResultMessage` surfaces why a turn was initiated — distinguishing application-submitted prompts (`"human"`) from background-task notifications, scheduled triggers, peer messages, and other session-injected turns. New exported types: `MessageOrigin`, `MessageOriginKind`, `TaskNotificationOriginSubkind` (#1199)
- **`resume_session_at` / `resume_drops_turn` options for truncating resume**: `ClaudeAgentOptions` now supports `resume_session_at` (fork a session at an earlier transcript entry) and `resume_drops_turn` (validate that only entries from a specific turn are discarded). Enables safe rewind-to-before-last-prompt without silently dropping unobserved messages (#1198)

### Bug Fixes

- **Seed `settings.json` into temp config dir on `SessionStore` resume**: Resuming from a `SessionStore` now copies `settings.json` and `cowork_settings.json` into the temporary config directory, preserving `apiKeyHelper` auth, user hooks, env vars, and permissions. Previously, hosts authenticating solely via `apiKeyHelper` would fail with "Not logged in" on resume (#1197)
- **Improved error messages for failed resume**: When the CLI rejects a resume (e.g. nonexistent session or `resume_drops_turn` guard failure), pending control requests like `initialize()` now receive the actual error text instead of a generic "Command failed with exit code 1" (#1198)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.229

## 0.2.136

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.228

## 0.2.135

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.227

## 0.2.134

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.226

## 0.2.133

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.225

## 0.2.132

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.224

## 0.2.131

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.223

## 0.2.130

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.222

## 0.2.129

### Breaking Changes

- **Skill name validation in `ClaudeAgentOptions.skills`**: Skill names containing parentheses, commas, control characters, wildcards (`*`, `:*`), leading `/`, surrounding whitespace, or surrogate code points now raise `ValueError` at connect time. `skills=["plugin:*"]` and `skills=["*"]` should be replaced with `skills="all"` or a `Skill(...)` rule in `allowed_tools`. Names with leading whitespace or `/` previously built rules that could never match (silently disabling the skill) and now raise explicitly (#1145)

### Bug Fixes

- **Validated skill names to prevent `--allowedTools` injection**: Skill names from `ClaudeAgentOptions(skills=[...])` were passed unchecked into the CLI's `--allowedTools` value, which splits on commas and spaces. A crafted name could inject extra permission rules. The transport now validates each name and rejects delimiter-carrying or malformed values (#1145)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.221

## 0.2.128

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.220

## 0.2.127

### Bug Fixes

- **Fixed premature stdin closure when background tasks are in flight**: `query()` no longer closes stdin on the first `result` frame when background tasks (e.g. `run_in_background: true` subagents) are still running. Previously, closing stdin too early caused SDK-MCP tool calls from background tasks to fail with `"Stream closed"` and silently bypassed PreToolUse hooks. Stdin now stays open until all in-flight tasks complete and the final result frame arrives (#1103)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.219

## 0.2.126

### New Features

- **`terminal_reason` on ResultMessage**: `ResultMessage.terminal_reason` now surfaces why the query loop ended (`"completed"`, `"max_turns"`, `"aborted_streaming"`, `"aborted_tools"`, etc.). A value of `"aborted_streaming"` or `"aborted_tools"` means the turn was cancelled via `ClaudeSDKClient.interrupt()`. Mirrors the TypeScript SDK's `SDKResultMessage.terminal_reason` (#1142)
- **Typed `model_usage` on ResultMessage**: `ResultMessage.model_usage` is now typed as `dict[str, ModelUsage]` instead of `dict[str, Any]`, with a new `ModelUsage` TypedDict that mirrors the TypeScript SDK's shape. Includes optional `canonicalModel` and `provider` fields for stable model identification across provider-specific aliases (#1143)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.218

## 0.2.125

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.217

## 0.2.124

### Bug Fixes

- **Refused batch script CLI spawning on Windows**: Blocked spawning `.bat`/`.cmd` CLI scripts (including npm's `claude.cmd` shim) on Windows to prevent command injection via cmd.exe metacharacter re-parsing (BatBadBut / CVE-2024-27980 class). Windows users relying on the npm shim should switch to the native installer, an explicit `claude.exe` path, or a platform wheel that bundles the CLI (#1127)
- **Windows cmd.exe metacharacter rejection**: `resume` and `session_id` values containing cmd.exe metacharacters (`& | < > ^ % ! "`) or newlines now raise `ValueError` on Windows, preventing injection even if a cmd.exe hop is reintroduced. POSIX behavior is unchanged (#1127)
- **Dash-prefixed `extra_args` value binding**: `extra_args` now uses `--flag=value` form when the value starts with `-`, preventing a dash-leading value from being misinterpreted as a separate CLI flag (#1127)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.216

## 0.2.123

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.215

## 0.2.122

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.214

## 0.2.121

### Bug Fixes

- **Fixed argv flag injection via `resume` and `session_id` options**: `--resume` and `--session-id` are now passed as single `=`-joined argv tokens (e.g. `--resume=<value>`) so that a dash-prefixed value is never misinterpreted as an independent CLI flag (#1123)

### Internal/Other Changes

- **Hardened build scripts against command injection via `CLAUDE_CLI_VERSION`**: Added version validation (`_cli_version_validation.py`) and eliminated shell interpolation in `download_cli.py` and `update_cli_version.py` so that a malformed version string cannot inject shell or Python code during builds (#1117)
- CI now lints and typechecks `scripts/` alongside `src/` and `tests/`
- CI CLI install steps now fail properly when `curl` errors (added `shell: bash` for `pipefail`)
- Updated bundled Claude CLI to version 2.1.212

## 0.2.120

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.211

## 0.2.119

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.210

## 0.2.118

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.209

## 0.2.117

### Bug Fixes

- **Escaped untrusted fields in Slack issue notification workflow**: Fixed the Slack notification workflow to properly escape issue titles and usernames using `jq` instead of bash substitution, preventing malformed JSON payloads and mrkdwn injection from specially crafted issue titles (#1116)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.208

## 0.2.116

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.207
- Fixed CI workspace trust so Claude Code honors project-scoped permission grants in checkout directories (#1085)

## 0.2.115

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.206

## 0.2.114

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.205

## 0.2.113

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.204

## 0.2.112

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.203

## 0.2.111

### Bug Fixes

- **Zombie CLI subprocess prevention**: Shielded subprocess cleanup from asyncio cancellation so `SIGTERM`/`SIGKILL` teardown always runs, preventing orphaned `claude` child processes when the parent task is cancelled (#1082)
- **Silent whitespace loss on large NDJSON lines**: Fixed the NDJSON parser silently dropping whitespace when a single line exceeded the 64 KiB stream buffer, which could corrupt tool output or assistant message content (#1083)
- **TypeError on non-dict message content**: Fixed an uncaught `TypeError` when the CLI emits a message whose `content` field is a plain string or other non-dict value instead of the expected list of content blocks (#1058)
- **`can_use_tool` shadowed by `allowed_tools`**: Added a runtime warning when a `can_use_tool` callback is registered alongside `allowed_tools` or `bypassPermissions`, which silently prevents the callback from ever firing (#1081)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.202
- Fixed e2e stderr test flakiness by running the query from a clean working directory (#1084)

## 0.2.110

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.191

## 0.2.109

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.190

## 0.2.108

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.187

## 0.2.107

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.186

## 0.2.106

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.185

## 0.2.105

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.183

## 0.2.104

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.181

## 0.2.103

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.179

## 0.2.102

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.178

## 0.2.101

### Bug Fixes

- **Typed `task_updated` lifecycle events**: Exposed terminal `system/task_updated` events as typed `TaskUpdatedMessage` with `task_id`, `patch`, `status`, `session_id`, and `uuid` fields. Consumers tracking active background tasks no longer hang when a task finishes via a `task_updated` message without a corresponding `TaskNotificationMessage`. Added `TaskUpdatedStatus` type and `TERMINAL_TASK_STATUSES` frozenset for reliable active-task bookkeeping (#1016)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.177

## 0.2.100

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.176

## 0.2.99

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.175

## 0.2.98

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.174

## 0.2.97

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.173

## 0.2.96

### Bug Fixes

- Pinned `mcp` dependency below 2.0.0 to prevent incompatible breaking changes (#1028)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.172

## 0.2.95

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.170

## 0.2.94

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.169

## 0.2.93

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.167

## 0.2.92

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.166

## 0.2.91

### Internal/Other Changes

- Switched test suite from `pytest-asyncio` to anyio's pytest plugin, running every async test under both asyncio and trio backends to catch backend-specific regressions in CI (#1021)
- Updated bundled Claude CLI to version 2.1.165

## 0.2.90

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.163

## 0.2.89

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.162

## 0.2.88

### Bug Fixes

- **Trio compatibility for session stores**: Ported `session_store` code paths (`TranscriptMirrorBatcher`, `session_resume`, `sessions`) from raw `asyncio` primitives to `anyio`, fixing a crash (`TypeError: trio.run received unrecognized yield message`) when passing `session_store=` to `query()` or `ClaudeSDKClient` under trio (#990)

### Internal/Other Changes

- Switched e2e CI jobs (`test-e2e`, `test-e2e-docker`, `test-examples`) from static API key to workload identity federation, using short-lived OIDC tokens with automatic refresh (#1018)
- Updated bundled Claude CLI to version 2.1.161

## 0.2.87

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.150
- Switched CI workflows from static API key to Workload Identity Federation for Claude authentication, using short-lived tokens instead of long-lived secrets (#984)

## 0.2.86

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.149

## 0.2.85

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.148

## 0.2.84

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.147

## 0.2.83

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.146

## 0.2.82

### New Features

- **`EffortLevel` type export**: Added a public `EffortLevel` type alias for Claude effort string levels (`"low"`, `"medium"`, `"high"`, `"max"`, `"xhigh"`) and exported it from the package root, making it available for downstream SDK wrappers and type annotations (#951)

### Bug Fixes

- **Stderr callback isolation**: Fixed an issue where a user-provided `stderr` callback that raises an exception would silently terminate the stderr reader loop, dropping all subsequent stderr lines for the rest of the session. Exceptions are now caught per-line so a failing callback does not prevent delivery of later lines (#932)
- **CancelledError in eager-flush done callback**: Fixed noisy `Exception in callback` log messages on shutdown when pending eager-flush tasks were cancelled. The done callback now gracefully handles `CancelledError` instead of unconditionally calling `Task.exception()` (#931)
- **Tighter `permission_suggestions` type**: Replaced `list[Any] | None` with `list[dict[str, Any]] | None` on `SDKControlPermissionRequest.permission_suggestions`, enabling proper type-checking on consumers of that field (#955)

### Documentation

- Clarified that `hooks` dispatch for a given event is concurrent (all matchers fire in parallel), not sequential, preventing incorrect assumptions about ordering-dependent hooks like rate limiters gating subsequent hooks (#956)

### Internal/Other Changes

- Bumped `mcp` dependency lower bound to `>=1.23.0` to address GHSA-9h52-p55h-vw2f (CVE-2025-66416), which disables DNS rebinding protection by default in older versions (#927)
- Stabilized eager-flush transcript mirror tests with deterministic wait helpers instead of fixed `asyncio.sleep(0)` yields (#933)
- Updated bundled Claude CLI to version 2.1.142

## 0.1.81

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.139

## 0.1.80

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.138

## 0.1.79

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.137

## 0.1.78

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.136

## 0.1.77

### Bug Fixes

- **Actionable error messages after error results**: Replaced the generic `Command failed with exit code 1` exception raised after an error result with one carrying the result's actual error text (e.g. "Reached maximum number of turns"), matching the TypeScript SDK behavior (#918)

### Documentation

- Deprecated `"Skill"` in `allowed_tools` in favor of the `skills` option on `ClaudeAgentOptions`, which provides more granular control over available skills (#924)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.133

## 0.1.76

### New Features

- **API error status on result messages**: Added `api_error_status: int | None` to `ResultMessage`, surfacing the HTTP status code (e.g. 429, 500, 529) from failing API calls. This provides a safe-to-log field for classifying API failures when `is_error=True` (#923)

### Bug Fixes

- **Permission suggestions deserialization**: Fixed `ToolPermissionContext.suggestions` containing raw dicts instead of `PermissionUpdate` instances. Added `PermissionUpdate.from_dict()` so suggestions from `can_use_tool` callbacks can be inspected and echoed back in `PermissionResultAllow(updated_permissions=...)` without `AttributeError` (#920)

### Internal/Other Changes

- Pinned third-party GitHub Actions to immutable commit SHAs (#919)
- Updated bundled Claude CLI to version 2.1.132

## 0.1.75

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.131

## 0.1.74

### New Features

- **Hook event streaming**: Added `include_hook_events` option to `ClaudeAgentOptions`. When set, hook events (PreToolUse, PostToolUse, Stop, etc.) are emitted by the CLI and yielded from the message stream as `HookEventMessage`, matching the TypeScript SDK's `includeHookEvents` (#917)
- **Defer hook decision**: Added support for the `"defer"` hook decision in `PreToolUseHookSpecificOutput.permissionDecision` and new `DeferredToolUse` dataclass on `ResultMessage.deferred_tool_use`, bringing parity with the TypeScript SDK's deferred tool use round trip (#865)
- **Strict MCP config**: Added `strict_mcp_config` option to `ClaudeAgentOptions`. When `True`, the CLI only uses MCP servers passed via `mcp_servers`, ignoring project, user, and global MCP configurations for fully deterministic server sets (#915)
- **Permission context enrichment**: Added `decision_reason`, `blocked_path`, `title`, `display_name`, and `description` fields to `ToolPermissionContext`, enabling richer permission prompts in `can_use_tool` callbacks (#909)
- **`updatedToolOutput` for post-tool hooks**: Added `updatedToolOutput` to `PostToolUseHookSpecificOutput` for replacing any tool's output before it reaches the model, not just MCP tools (#911)
- **`xhigh` effort level**: Added `"xhigh"` to the `effort` Literal on `ClaudeAgentOptions` and `AgentDefinition`, an Opus 4.7-specific level that falls back to `high` on other models (#914)
- **Subprocess cleanup on parent exit**: Registered an atexit handler to terminate live CLI subprocesses when the parent process exits, preventing orphaned `claude` processes from leaking (#916)

### Bug Fixes

- **ResourceWarning on disconnect**: Fixed `ResourceWarning: Unclosed <MemoryObjectReceiveStream>` emitted on `ClaudeSDKClient` disconnect and `query()` cleanup by closing the receive stream at the consumer boundary (#908)
- **Session `created_at` timestamp**: Fixed `list_sessions()` returning `created_at=None` for sessions whose first JSONL record lacks a `timestamp` field by scanning the full head buffer instead of only the first line (#907)

### Documentation

- Clarified that `can_use_tool` fires only on `"ask"` permission decisions, not on `"allow"` or `"deny"` (#912)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.129

## 0.1.73

### New Features

- **Eager session store flushing**: Added `session_store_flush` option to `ClaudeAgentOptions` (`"batched"` or `"eager"`). When set to `"eager"`, the transcript mirror delivers frames to `SessionStore.append()` in near-real-time instead of waiting for the end-of-turn flush, enabling live-tailing UIs, cross-process resume, and crash-durability use cases (#905)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.128

## 0.1.72

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.126

## 0.1.71

### New Features

- **Domain allowlist fields for sandbox network config**: Added `allowedDomains`, `deniedDomains`, `allowManagedDomainsOnly`, and `allowMachLookup` fields to `SandboxNetworkConfig`, bringing parity with the TypeScript schema and enabling Python SDK users to configure network allowlists with proper type hints (#893)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.123

## 0.1.70

### Bug Fixes

- **In-process MCP tool results silently lost with older `mcp` versions**: Bumped the `mcp` dependency floor to `>=1.19.0`. Older versions mishandled `CallToolResult` returns from SDK MCP tool handlers, causing the model to receive a validation-error blob instead of the actual tool output (#891)
- **Trio nursery corruption on early cancellation**: Fixed `RuntimeError: Nursery stack corrupted` when breaking out of `query()` iteration inside a trio nursery with `options.stderr` set. The stderr reader now uses `spawn_detached()` instead of manually managing a task group, matching the approach already used for the read loop (#885)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.122

## 0.1.69

### Documentation

- Added docstrings to `ClaudeAgentOptions` fields for improved IDE autocompletion and inline documentation (#873)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.121

## 0.1.68

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.119

## 0.1.67

### Bug Fixes

- **Trio compatibility restored**: Fixed `RuntimeError: no running event loop` when using `ClaudeSDKClient` or `query()` under trio, a regression introduced in v0.1.51. Uses sniffio-based dispatch to select the correct async primitive (`asyncio.Task` vs `trio.lowlevel.spawn_system_task`) at runtime while preserving the asyncio CPU-spin and cancel-scope fixes from #746 (#870)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.120
- Added `sniffio>=1.0.0` as an explicit runtime dependency (already a transitive dep of anyio)

## 0.1.66

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.119

## 0.1.65

### New Features

- **Batch session summaries**: Added `SessionStore.list_session_summaries()` optional protocol method and `fold_session_summary()` helper for O(1)-per-session list views. Stores that maintain append-time summary sidecars can now serve `list_sessions_from_store()` without loading full transcripts, reducing round-trips from N to 1 for N sessions (#847)
- **Import local sessions to store**: Added `import_session_to_store()` for replaying a local on-disk session into any `SessionStore` adapter, enabling migration from local storage to remote stores (#858)
- **Thinking display control**: Added `display` field to `ThinkingConfig` types, forwarded as `--thinking-display` to the CLI. This lets callers override Opus 4.7's default `"omitted"` behavior and receive summarized thinking text (#830)
- **Server tool use and advisor result blocks**: Added `ServerToolUseBlock` and `AdvisorToolResultBlock` content block types, surfacing server-executed tool calls (e.g., `advisor`, `web_search`) and their results that were previously silently dropped (#836)

### Bug Fixes

- **Missing content blocks**: Fixed `server_tool_use` and `advisor_tool_result` content blocks being silently dropped by the message parser, which caused messages carrying only server-side tool calls to arrive as empty `AssistantMessage(content=[])` (#836)

### Documentation

- Fixed misleading `permission_mode` docstrings: `dontAsk` now correctly described as denying unapproved tools (was inverted), and `auto` clarified as using a model classifier (#863)

### Internal/Other Changes

- Dropped `--debug-to-stderr` detection from the transport layer in preparation for CLI flag removal; stderr piping now depends solely on whether a `stderr` callback is registered (#860)
- Added bounded retry on session mirror append and UUID idempotency documentation (#857)
- Updated bundled Claude CLI to version 2.1.118

## 0.1.64

### New Features

- **SessionStore adapter**: Full SessionStore support at parity with the TypeScript SDK. Includes a `SessionStore` protocol with 5 methods (`append`, `load`, `list_sessions`, `delete`, `list_subkeys`), `InMemorySessionStore` reference implementation, transcript mirroring via `--session-mirror`, session resume from store, and 9 new async store-backed helper functions (`list_sessions_from_store`, `get_session_messages_from_store`, `fork_session_via_store`, etc.). Also adds a 13-contract conformance test harness at `claude_agent_sdk.testing.run_session_store_conformance` for third-party adapter authors (#837)
- **Reference SessionStore adapters**: Three copy-in reference `SessionStore` adapters under `examples/session_stores/` — S3 (JSONL part files, mirrors the TS S3 reference), Redis (RPUSH/LRANGE lists + zset index), and Postgres (`asyncpg` + jsonb rows). Not shipped in the wheel; users copy the file they need into their project (#842)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.116

## 0.1.63

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.114

## 0.1.62

### New Features

- **Top-level `skills` option**: Added `skills` parameter to `ClaudeAgentOptions` for enabling skills on the main session without manually configuring `allowed_tools` and `setting_sources`. Supports `"all"` for every discovered skill, a list of named skills, or `[]` to suppress all skills (#804)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.113

## 0.1.61

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.112

## 0.1.60

### New Features

- **Subagent transcript helpers**: Added `list_subagents()` and `get_subagent_messages()` session helpers for reading subagent transcripts, enabling inspection of subagent message chains spawned during a session (#825)
- **Distributed tracing**: Propagate W3C trace context (`TRACEPARENT`/`TRACESTATE`) to the CLI subprocess when an OpenTelemetry span is active, connecting SDK and CLI traces end-to-end. Install with `pip install claude-agent-sdk[otel]` for optional OpenTelemetry support (#821)
- **Cascading session deletion**: `delete_session()` now removes the sibling subagent transcript directory alongside the session file, matching TypeScript SDK behavior (#805)

### Bug Fixes

- **Empty setting sources**: Fixed `setting_sources=[]` being silently dropped (treated as falsy), which caused the CLI to load default settings instead of disabling all filesystem settings. An empty list now correctly passes `--setting-sources=` to disable all sources (#822)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.111

## 0.1.59

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.105

## 0.1.58

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.97

## 0.1.57

### New Features

- **Cross-user prompt caching**: Added `exclude_dynamic_sections` option to `SystemPromptPreset`, enabling cross-user prompt cache hits by moving per-user dynamic sections (working directory, memory, git status) out of the system prompt (#797)
- **Auto permission mode**: Added `"auto"` to the `PermissionMode` type, bringing parity with the TypeScript SDK and CLI v2.1.90+ (#785)

### Bug Fixes

- **Thinking configuration**: Fixed `thinking={"type": "adaptive"}` incorrectly mapping to `--max-thinking-tokens 32000` instead of `--thinking adaptive`. The `disabled` type similarly now uses `--thinking disabled` instead of `--max-thinking-tokens 0`, matching the TypeScript SDK behavior (#796)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.96

## 0.1.56

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.92

## 0.1.55

### Bug Fixes

- **MCP large tool results**: Forward `maxResultSizeChars` from `ToolAnnotations` via `_meta` to bypass Zod annotation stripping in the CLI, fixing silent truncation of large MCP tool results (>50K chars) (#756)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.91

## 0.1.53

### Bug Fixes

- **Setting sources flag**: Fixed `--setting-sources` being passed as an empty string when not provided, which caused the CLI to misparse subsequent flags (#778)
- **String prompt deadlock**: Fixed deadlock when using `query()` with a string prompt and hooks/MCP servers that trigger many tool calls, by spawning `wait_for_result_and_end_input()` as a background task (#780)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.88

## 0.1.52

### New Features

- **Context usage**: Added `get_context_usage()` method to `ClaudeSDKClient` for querying context window usage by category (#764)
- **Annotated parameter descriptions**: The `@tool` decorator and `create_sdk_mcp_server` now support `typing.Annotated` for per-parameter descriptions in JSON Schema (#762)
- **ToolPermissionContext fields**: Exposed `tool_use_id` and `agent_id` in `ToolPermissionContext` for distinguishing parallel permission requests (#754)
- **Session ID option**: Added `session_id` option to `ClaudeAgentOptions` for specifying custom session IDs (#750)

### Bug Fixes

- **String prompt in connect()**: Fixed `connect(prompt="...")` silently dropping the string prompt, causing `receive_messages()` to hang indefinitely (#769)
- **Cancel request handling**: Implemented `control_cancel_request` handling so in-flight hook callbacks are properly cancelled when the CLI abandons them (#751)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.87
- Increased CI timeout for example tests and reduced sleep duration in error handling example (#760)

## 0.1.51

### New Features

- **Session management**: Added `fork_session()`, `delete_session()`, and offset-based pagination for session listing (#744)
- **Task budget**: Added `task_budget` option for token budget management (#747)
- **SystemPromptFile**: Added support for `--system-prompt-file` CLI flag via `SystemPromptFile` (#591)
- **AgentDefinition fields**: Added `disallowedTools`, `maxTurns`, and `initialPrompt` to `AgentDefinition` (#759)
- **Preserved fields**: Preserve dropped fields on `AssistantMessage` and `ResultMessage` for forward compatibility (#718)

### Bug Fixes

- **Python 3.10 compatibility**: Use `typing_extensions.TypedDict` on Python 3.10 for `NotRequired` support (#761)
- **ResultMessage errors field**: Added missing `errors` field to `ResultMessage` (#749)
- **Async generator cleanup**: Resolved cross-task cancel scope `RuntimeError` on async generator cleanup (#746)
- **MCP tool input_schema**: Convert `TypedDict` input_schema to proper JSON Schema in SDK MCP tools (#736)
- **initialize_timeout**: Pass `initialize_timeout` from env var in `query()` (#743)
- **Async event loop blocking**: Defer CLI discovery to `connect()` to avoid blocking async event loops (#722)
- **Permission mode**: Added missing `dontAsk` permission mode to types (#719)
- **Environment filtering**: Filter `CLAUDECODE` env var from subprocess environment (#732)
- **Process cleanup**: Added `SIGKILL` fallback when `SIGTERM` handler blocks in `close()` (#729)
- **Duplicate warning**: Removed duplicate version warning and included CLI path (#720)
- **MCP resource types**: Handle `resource_link` and embedded resource content types in SDK MCP tools (#725)
- **Stdin timeout**: Removed stdin timeout for hooks and SDK MCP servers (#731)
- **Stdout parsing**: Skip non-JSON lines on CLI stdout to prevent buffer corruption (#723)
- **MCP error propagation**: Propagate `is_error` flag from SDK MCP tool results (#717)
- **Install script**: Retry `install.sh` fetch on 429 with pipefail + jitter (#708)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.85

## 0.1.50

### New Features

- **Session info**: Added `tag` and `created_at` fields to `SDKSessionInfo` and new `get_session_info()` function for retrieving session metadata (#667)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.81
- Hardened PyPI publish workflow against partial-upload failures (#700)
- Added daily PyPI storage quota monitoring (#705)

## 0.1.49

### New Features

- **AgentDefinition**: Added `skills`, `memory`, and `mcpServers` fields (#684)
- **AssistantMessage usage**: Preserve per-turn `usage` on `AssistantMessage` (#685)
- **Session tagging**: Added `tag_session()` with Unicode sanitization (#670)
- **Session renaming**: Added `rename_session()` (#668)
- **RateLimitEvent**: Added typed `RateLimitEvent` message (#648)

### Bug Fixes

- **CLAUDE_CODE_ENTRYPOINT**: Use default-if-absent semantics to match TS SDK (#686)
- **Fine-grained tool streaming**: Reverted the env-var workaround from 0.1.48; partial-message delivery is now handled upstream (#671)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.77
- Added macOS x86_64 wheel to the published matrix (#661)
- Upload wheel-check artifacts in CI (#662)
- Docs: clarified `allowed_tools` as a permission allowlist (#649)

## 0.1.48

### Bug Fixes

- **Fine-grained tool streaming**: Fixed `include_partial_messages=True` not delivering `input_json_delta` events by enabling the `CLAUDE_CODE_ENABLE_FINE_GRAINED_TOOL_STREAMING` environment variable in the subprocess. This regression affected versions 0.1.36 through 0.1.47 for users without the server-side feature flag (#644)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.71

## 0.1.47

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.70

## 0.1.46

### New Features

- **Session history functions**: Added `list_sessions()` and `get_session_messages()` top-level functions for retrieving past session data (#622)
- **MCP control methods**: Added `add_mcp_server()`, `remove_mcp_server()`, and typed `McpServerStatus` for runtime MCP server management (#620)
- **Typed task messages**: Added `TaskStarted`, `TaskProgress`, and `TaskNotification` message subclasses for better type safety when handling task-related events (#621)
- **ResultMessage stop_reason**: Added `stop_reason` field to `ResultMessage` for inspecting why a conversation turn ended (#619)
- **Hook input enhancements**: Added `agent_id` and `agent_type` fields to tool-lifecycle hook inputs (`PreToolUseHookInput`, `PostToolUseHookInput`, `PostToolUseFailureHookInput`) (#628)

### Bug Fixes

- **String prompt MCP initialization**: Fixed an issue where passing a string prompt would close stdin before MCP server initialization completed, causing MCP servers to fail to register (#630)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.69

## 0.1.45

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.63

## 0.1.44

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.59

## 0.1.43

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.56

## 0.1.42

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.55

## 0.1.41

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.52

## 0.1.40

### Bug Fixes

- **Unknown message type handling**: Fixed an issue where unrecognized CLI message types (e.g., `rate_limit_event`) would crash the session by raising `MessageParseError`. Unknown message types are now silently skipped, making the SDK forward-compatible with future CLI message types (#598)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.51

## 0.1.39

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.49

## 0.1.38

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.47

## 0.1.37

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.44

## 0.1.36

### New Features

- **Thinking configuration**: Added `ThinkingConfig` types (`ThinkingConfigAdaptive`, `ThinkingConfigEnabled`, `ThinkingConfigDisabled`) and `thinking` field to `ClaudeAgentOptions` for fine-grained control over extended thinking behavior. The new `thinking` field takes precedence over the now-deprecated `max_thinking_tokens` field (#565)
- **Effort option**: Added `effort` field to `ClaudeAgentOptions` supporting `"low"`, `"medium"`, `"high"`, and `"max"` values for controlling thinking depth (#565)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.42

## 0.1.35

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.39

## 0.1.34

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.38
- Updated CI workflows to use Claude Opus 4.6 model (#556)

## 0.1.33

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.37

## 0.1.32

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.36

## 0.1.31

### New Features

- **MCP tool annotations support**: Added support for MCP tool annotations via the `@tool` decorator's new `annotations` parameter, allowing developers to specify metadata hints like `readOnlyHint`, `destructiveHint`, `idempotentHint`, and `openWorldHint`. Re-exported `ToolAnnotations` from `claude_agent_sdk` for convenience (#551)

### Bug Fixes

- **Large agent definitions**: Fixed an issue where large agent definitions would silently fail to register due to platform-specific CLI argument size limits (ARG_MAX). Agent definitions are now sent via the initialize control request through stdin, matching the TypeScript SDK approach and allowing arbitrarily large agent payloads (#468)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.33

## 0.1.30

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.32

## 0.1.29

### New Features

- **New hook events**: Added support for three new hook event types (#545):
  - `Notification` — for handling notification events with `NotificationHookInput` and `NotificationHookSpecificOutput`
  - `SubagentStart` — for handling subagent startup with `SubagentStartHookInput` and `SubagentStartHookSpecificOutput`
  - `PermissionRequest` — for handling permission requests with `PermissionRequestHookInput` and `PermissionRequestHookSpecificOutput`

- **Enhanced hook input/output types**: Added missing fields to existing hook types (#545):
  - `PreToolUseHookInput`: added `tool_use_id`
  - `PostToolUseHookInput`: added `tool_use_id`
  - `SubagentStopHookInput`: added `agent_id`, `agent_transcript_path`, `agent_type`
  - `PreToolUseHookSpecificOutput`: added `additionalContext`
  - `PostToolUseHookSpecificOutput`: added `updatedMCPToolOutput`

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.31

## 0.1.28

### Bug Fixes

- **AssistantMessage error field**: Fixed `AssistantMessage.error` field not being populated due to incorrect data path. The error field is now correctly read from the top level of the response (#506)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.30

## 0.1.27

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.29

## 0.1.26

### New Features

- **PostToolUseFailure hook event**: Added `PostToolUseFailure` hook event type for handling tool use failures, including `PostToolUseFailureHookInput` and `PostToolUseFailureHookSpecificOutput` types (#535)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.27

## 0.1.25

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.23

## 0.1.24

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.22

## 0.1.23

### Features

- **MCP status querying**: Added public `get_mcp_status()` method to `ClaudeSDKClient` for querying MCP server connection status without accessing private internals (#516)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.20

## 0.1.22

### Features

- Added `tool_use_result` field to `UserMessage` (#495)

### Bug Fixes

- Added permissions to release job in auto-release workflow (#504)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.19
- Extracted build-and-publish workflow into reusable component (#488)

## 0.1.21

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.15

## 0.1.20

### Bug Fixes

- **Permission callback test reliability**: Improved robustness of permission callback end-to-end tests (#485)

### Documentation

- Updated Claude Agent SDK documentation link (#442)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.9
- **CI improvements**: Updated claude-code actions from @beta to @v1 (#467)

## 0.1.19

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.1.1
- **CI improvements**: Jobs requiring secrets now skip when running from forks (#451)
- Fixed YAML syntax error in create-release-tag workflow (#429)

## 0.1.18

### Internal/Other Changes

- **Docker-based test infrastructure**: Added Docker support for running e2e tests in containerized environments, helping catch Docker-specific issues (#424)
- Updated bundled Claude CLI to version 2.0.72

## 0.1.17

### New Features

- **UserMessage UUID field**: Added `uuid` field to `UserMessage` response type, making it easier to use the `rewind_files()` method by providing direct access to message identifiers needed for file checkpointing (#418)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.0.70

## 0.1.16

### Bug Fixes

- **Rate limit detection**: Fixed parsing of the `error` field in `AssistantMessage`, enabling applications to detect and handle API errors like rate limits. Previously, the `error` field was defined but never populated from CLI responses (#405)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.0.68

## 0.1.15

### New Features

- **File checkpointing and rewind**: Added `enable_file_checkpointing` option to `ClaudeAgentOptions` and `rewind_files(user_message_id)` method to `ClaudeSDKClient` and `Query`. This enables reverting file changes made during a session back to a specific checkpoint, useful for exploring different approaches or recovering from unwanted modifications (#395)

### Documentation

- Added license and terms section to README (#399)

## 0.1.14

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.0.62

## 0.1.13

### Bug Fixes

- **Faster error handling**: CLI errors (e.g., invalid session ID) now propagate to pending requests immediately instead of waiting for the 60-second timeout (#388)
- **Pydantic 2.12+ compatibility**: Fixed `PydanticUserError` caused by `McpServer` type only being imported under `TYPE_CHECKING` (#385)
- **Concurrent subagent writes**: Added write lock to prevent `BusyResourceError` when multiple subagents invoke MCP tools in parallel (#391)

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.0.59

## 0.1.12

### New Features

- **Tools option**: Added `tools` option to `ClaudeAgentOptions` for controlling the base set of available tools, matching the TypeScript SDK functionality. Supports three modes:
  - Array of tool names to specify which tools should be available (e.g., `["Read", "Edit", "Bash"]`)
  - Empty array `[]` to disable all built-in tools
  - Preset object `{"type": "preset", "preset": "claude_code"}` to use the default Claude Code toolset
- **SDK beta support**: Added `betas` option to `ClaudeAgentOptions` for enabling Anthropic API beta features. Currently supports `"context-1m-2025-08-07"` for extended context window

## 0.1.11

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.0.57

## 0.1.10

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.0.53

## 0.1.9

### Internal/Other Changes

- Updated bundled Claude CLI to version 2.0.49

## 0.1.8

### Features

- Claude Code is now included by default in the package, removing the requirement to install it separately. If you do wish to use a separately installed build, use the `cli_path` field in `Options`.

## 0.1.7

### Features

- **Structured outputs support**: Agents can now return validated JSON matching your schema. See https://docs.claude.com/en/docs/agent-sdk/structured-outputs. (#340)
- **Fallback model handling**: Added automatic fallback model handling for improved reliability and parity with the TypeScript SDK. When the primary model is unavailable, the SDK will automatically use a fallback model (#317)
- **Local Claude CLI support**: Added support for using a locally installed Claude CLI from `~/.claude/local/claude`, enabling development and testing with custom Claude CLI builds (#302)

## 0.1.6

### Features

- **Max budget control**: Added `max_budget_usd` option to set a maximum spending limit in USD for SDK sessions. When the budget is exceeded, the session will automatically terminate, helping prevent unexpected costs (#293)
- **Extended thinking configuration**: Added `max_thinking_tokens` option to control the maximum number of tokens allocated for Claude's internal reasoning process. This allows fine-tuning of the balance between response quality and token usage (#298)

### Bug Fixes

- **System prompt defaults**: Fixed issue where a default system prompt was being used when none was specified. The SDK now correctly uses an empty system prompt by default, giving users full control over agent behavior (#290)

## 0.1.5

### Features

- **Plugin support**: Added the ability to load Claude Code plugins programmatically through the SDK. Plugins can be specified using the new `plugins` field in `ClaudeAgentOptions` with a `SdkPluginConfig` type that supports loading local plugins by path. This enables SDK applications to extend functionality with custom commands and capabilities defined in plugin directories

## 0.1.4

### Features

- **Skip version check**: Added `CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK` environment variable to allow users to disable the Claude Code version check. Set this environment variable to skip the minimum version validation when the SDK connects to Claude Code. (Only recommended if you already have Claude Code 2.0.0 or higher installed, otherwise some functionality may break)
- SDK MCP server tool calls can now return image content blocks

## 0.1.3

### Features

- **Strongly-typed hook inputs**: Added typed hook input structures (`PreToolUseHookInput`, `PostToolUseHookInput`, `UserPromptSubmitHookInput`, etc.) using TypedDict for better IDE autocomplete and type safety. Hook callbacks now receive fully typed input parameters

### Bug Fixes

- **Hook output field conversion**: Fixed bug where Python-safe field names (`async_`, `continue_`) in hook outputs were not being converted to CLI format (`async`, `continue`). This caused hook control fields to be silently ignored, preventing proper hook behavior. The SDK now automatically converts field names when communicating with the CLI

### Internal/Other Changes

- **CI/CD**: Re-enabled Windows testing in the end-to-end test workflow. Windows CI had been temporarily disabled but is now fully operational across all test suites

## 0.1.2

### Bug Fixes

- **Hook output fields**: Added missing hook output fields to match the TypeScript SDK, including `reason`, `continue_`, `suppressOutput`, and `stopReason`. The `decision` field now properly supports both "approve" and "block" values. Added `AsyncHookJSONOutput` type for deferred hook execution and proper typing for `hookSpecificOutput` with discriminated unions

## 0.1.1

### Features

- **Minimum Claude Code version check**: Added version validation to ensure Claude Code 2.0.0+ is installed. The SDK will display a warning if an older version is detected, helping prevent compatibility issues
- **Updated PermissionResult types**: Aligned permission result types with the latest control protocol for better type safety and compatibility

### Improvements

- **Model references**: Updated all examples and tests to use the simplified `claude-sonnet-4-5` model identifier instead of dated version strings

## 0.1.0

Introducing the Claude Agent SDK! The Claude Code SDK has been renamed to better reflect its capabilities for building AI agents across all domains, not just coding.

### Breaking Changes

#### Type Name Changes

- **ClaudeCodeOptions renamed to ClaudeAgentOptions**: The options type has been renamed to match the new SDK branding. Update all imports and type references:

  ```python
  # Before
  from claude_agent_sdk import query, ClaudeCodeOptions
  options = ClaudeCodeOptions(...)

  # After
  from claude_agent_sdk import query, ClaudeAgentOptions
  options = ClaudeAgentOptions(...)
  ```

#### System Prompt Changes

- **Merged prompt options**: The `custom_system_prompt` and `append_system_prompt` fields have been merged into a single `system_prompt` field for simpler configuration
- **No default system prompt**: The Claude Code system prompt is no longer included by default, giving you full control over agent behavior. To use the Claude Code system prompt, explicitly set:
  ```python
  system_prompt={"type": "preset", "preset": "claude_code"}
  ```

#### Settings Isolation

- **No filesystem settings by default** (until 0.1.53): Settings files (`settings.json`, `CLAUDE.md`), slash commands, and subagents are no longer loaded automatically. Since 0.1.53, filesystem settings load unless you opt out; use `setting_sources=[]` (0.1.60 or later)
- **Explicit settings control**: Use the new `setting_sources` field to specify which settings locations to load: `["user", "project", "local"]`

For full migration instructions, see our [migration guide](https://docs.claude.com/en/docs/claude-code/sdk/migration-guide).

### New Features

- **Programmatic subagents**: Subagents can now be defined inline in code using the `agents` option, enabling dynamic agent creation without filesystem dependencies. [Learn more](https://docs.claude.com/en/api/agent-sdk/subagents)
- **Session forking**: Resume sessions with the new `fork_session` option to branch conversations and explore different approaches from the same starting point. [Learn more](https://docs.claude.com/en/api/agent-sdk/sessions)
- **Granular settings control**: The `setting_sources` option gives you fine-grained control over which filesystem settings to load, improving isolation for CI/CD, testing, and production deployments

### Documentation

- Comprehensive documentation now available in the [API Guide](https://docs.claude.com/en/api/agent-sdk/overview)
- New guides for [Custom Tools](https://docs.claude.com/en/api/agent-sdk/custom-tools), [Permissions](https://docs.claude.com/en/api/agent-sdk/permissions), [Session Management](https://docs.claude.com/en/api/agent-sdk/sessions), and more
- Complete [Python API reference](https://docs.claude.com/en/api/agent-sdk/python)

## 0.0.22

- Introduce custom tools, implemented as in-process MCP servers.
- Introduce hooks.
- Update internal `Transport` class to lower-level interface.
- `ClaudeSDKClient` can no longer be run in different async contexts.

## 0.0.19

- Add `ClaudeCodeOptions.add_dirs` for `--add-dir`
- Fix ClaudeCodeSDK hanging when MCP servers log to Claude Code stderr

## 0.0.18

- Add `ClaudeCodeOptions.settings` for `--settings`

## 0.0.17

- Remove dependency on asyncio for Trio compatibility

## 0.0.16

- Introduce ClaudeSDKClient for bidirectional streaming conversation
- Support Message input, not just string prompts, in query()
- Raise explicit error if the cwd does not exist

## 0.0.14

- Add safety limits to Claude Code CLI stderr reading
- Improve handling of output JSON messages split across multiple stream reads

## 0.0.13

- Update MCP (Model Context Protocol) types to align with Claude Code expectations
- Fix multi-line buffering issue
- Rename cost_usd to total_cost_usd in API responses
- Fix optional cost fields handling
