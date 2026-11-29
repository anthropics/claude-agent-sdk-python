# Claude Agent SDK for Python

Python SDK for Claude Agent. See the [Claude Agent SDK documentation](https://platform.claude.com/docs/en/agent-sdk/python) for more information.

## Installation

```bash
pip install claude-agent-sdk
```

**Prerequisites:**

- Python 3.10+

**Note:** The Claude Code CLI is automatically bundled with the package - no separate installation required! The SDK will use the bundled CLI by default. If you prefer to use a system-wide installation or a specific version, you can:

- Install Claude Code separately: `curl -fsSL https://claude.ai/install.sh | bash`
- Specify a custom path: `ClaudeAgentOptions(cli_path="/path/to/claude")`

## Quick Start

```python
import anyio
from claude_agent_sdk import query

async def main():
    async for message in query(prompt="What is 2 + 2?"):
        print(message)

anyio.run(main)
```

## Basic Usage: query()

`query()` is an async function for querying Claude Code. It returns an `AsyncIterator` of response messages. See [src/claude_agent_sdk/query.py](src/claude_agent_sdk/query.py).

```python
from claude_agent_sdk import query, ClaudeAgentOptions, AssistantMessage, TextBlock

# Simple query
async for message in query(prompt="Hello Claude"):
    if isinstance(message, AssistantMessage):
        for block in message.content:
            if isinstance(block, TextBlock):
                print(block.text)

# With options
options = ClaudeAgentOptions(
    system_prompt="You are a helpful assistant",
    max_turns=1
)

async for message in query(prompt="Tell me a joke", options=options):
    print(message)
```

### Using Tools

By default, Claude has access to the full [Claude Code toolset](https://code.claude.com/docs/en/settings#tools-available-to-claude) (Read, Write, Edit, Bash, and others). `allowed_tools` is a permission allowlist: listed tools are auto-approved, and unlisted tools fall through to `permission_mode` and `can_use_tool` for a decision. It does not remove tools from Claude's toolset. To block specific tools, use `disallowed_tools`. See the [permissions guide](https://platform.claude.com/docs/en/agent-sdk/permissions) for the full evaluation order.

```python
options = ClaudeAgentOptions(
    allowed_tools=["Read", "Write", "Bash"],  # auto-approve these tools
    permission_mode='acceptEdits'  # auto-accept file edits
)

async for message in query(
    prompt="Create a hello.py file",
    options=options
):
    # Process tool use and results
    pass
```

### Working Directory

```python
from pathlib import Path

options = ClaudeAgentOptions(
    cwd="/path/to/project"  # or Path("/path/to/project")
)
```

### System Prompt

By default, Claude Code builds the system prompt on a session's first request, records it, and reuses it on every later request, including after you resume the session. A changed custom prompt, or changed `append` text on the `claude_code` preset, then has no effect until the session is compacted or you start a new session. To rebuild the prompt on every request instead, for example while you iterate on its wording, set `snapshot` to `False` in the `{"type": "preset", ...}` or `{"type": "custom", ...}` dict:

```python
options = ClaudeAgentOptions(
    system_prompt={"type": "custom", "prompt": "You are a release bot.", "snapshot": False}
)
```

Requires Claude Code CLI 2.1.257 or later. Before 2.1.265, a session with an `append` or custom prompt recorded it only when `snapshot` was True. See [Modifying system prompts](https://code.claude.com/docs/en/agent-sdk/modifying-system-prompts#change-the-prompt-of-an-existing-session) for details.

## Subscription-only credentials (OAuth token)

A personal agent can bill a Claude subscription instead of an API key by
setting `CLAUDE_CODE_OAUTH_TOKEN` to a token from `claude setup-token`. That
token needs a Pro, Max, Ultra, Team, or Enterprise plan. Setting it is not
enough to select it: Claude Code resolves credentials in a fixed order, and an
`ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `apiKeyHelper` credential, saved
Console key, profile, or cloud-provider selection outranks the OAuth token. In
non-interactive runs an `ANTHROPIC_API_KEY` is always used when present, even
if the token is set.

This section shows a supported route that removes the fallbacks, then verifies
before the first model request that the selected route is the subscription
OAuth one.

> This route is for an agent that runs on the operator's own subscription.
> Anthropic does not allow third-party products to offer claude.ai login, and
> the Agent SDK quickstart directs products and services to API-key auth.

### Remove every credential that outranks the token

`ClaudeAgentOptions.env` is merged over `os.environ`, so it can override a
variable but cannot remove one. Remove the fallbacks from the process before
the CLI starts, keep the OAuth token in the child environment, and point
`CLAUDE_CONFIG_DIR` at an empty directory so no saved `/login` credential or
`apiKeyHelper` is found. `setting_sources=[]` skips the user, project, and
local settings files as well.

```python
import os
import tempfile

from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient


# Credentials that outrank CLAUDE_CODE_OAUTH_TOKEN, plus provider selectors.
DISALLOWED_ENV = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_PROFILE",
    "ANTHROPIC_FEDERATION_RULE_ID",
    "ANTHROPIC_ORGANIZATION_ID",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDE_CODE_USE_ANTHROPIC_AWS",
)


class CredentialRouteError(RuntimeError):
    """The session is not on the subscription OAuth route."""


def subscription_options(token: str) -> ClaudeAgentOptions:
    for name in DISALLOWED_ENV:
        os.environ.pop(name, None)
    return ClaudeAgentOptions(
        env={
            "CLAUDE_CODE_OAUTH_TOKEN": token,
            # Empty directory: no saved login, settings, or apiKeyHelper.
            "CLAUDE_CONFIG_DIR": tempfile.mkdtemp(prefix="claude-subscription-"),
        },
        setting_sources=[],
    )
```

If the process hosts other sessions, start it with a pre-cleaned environment
instead of mutating `os.environ`, and do not pass `--bare` (via
`extra_args`): bare mode does not read `CLAUDE_CODE_OAUTH_TOKEN`.

### Verify the route before inference

`connect()` starts the CLI and sends only the control-protocol `initialize`
request; it sends no prompt. `get_server_info()` returns that response
unchanged, including an `account` object on current CLIs. Check it before you
send anything, and raise instead of prompting when a value is missing or
unrecognized:

```python
def require_subscription_route(server_info: dict | None) -> dict:
    """Fail closed unless the CLI reports claude.ai OAuth, first party."""
    account = (server_info or {}).get("account")
    if not isinstance(account, dict):
        raise CredentialRouteError("CLI reported no account metadata")
    provider = account.get("apiProvider")
    if provider not in (None, "firstParty"):
        raise CredentialRouteError(f"API provider is {provider!r}")
    if account.get("apiKeySource") not in (None, "none"):
        raise CredentialRouteError(
            f"API key credential in use: {account['apiKeySource']!r}"
        )
    if account.get("tokenSource") != "CLAUDE_CODE_OAUTH_TOKEN":
        raise CredentialRouteError(
            "token source is "
            f"{account.get('tokenSource')!r}, not 'CLAUDE_CODE_OAUTH_TOKEN'"
        )
    return account  # subscriptionType may be absent; do not require it


async def run(token: str, prompt: str) -> None:
    async with ClaudeSDKClient(subscription_options(token)) as client:
        require_subscription_route(await client.get_server_info())
        # No prompt has been sent yet; only now is the route trusted.
        await client.query(prompt)
        async for message in client.receive_response():
            if isinstance(message, ResultMessage) and message.is_error:
                raise CredentialRouteError(message.result or "request failed")
```

What each observation establishes:

| Observation | Reported values | What it establishes |
| --- | --- | --- |
| `account["tokenSource"]` | `"CLAUDE_CODE_OAUTH_TOKEN"` for this route, `"none"` when no token credential is in use, `"ANTHROPIC_AUTH_TOKEN"` for a bearer token, `"apiKeyHelper"` for a helper; absent in a saved-login test and for a cloud provider | Only `"CLAUDE_CODE_OAUTH_TOKEN"` names the explicit env-token route. Any other value, or a missing one, must fail closed. |
| `account["apiKeySource"]` | absent when no API key is in use; `"ANTHROPIC_API_KEY"`, `"apiKeyHelper"`, or `"/login managed key"` when one is. The CLI docs also list `"none"`, which these tests did not observe. | Any key source disproves the route. Absent is the normal OAuth case but is also unknown, so the `tokenSource` check carries the decision. With both the token and an API key set, both fields are populated and the key outranks the token. |
| `account["apiProvider"]` | `"firstParty"` or `"bedrock"` (both observed); other cloud and gateway values per the CLI docs, or absent on older CLIs | claude.ai OAuth billing applies only on `"firstParty"`. A cloud provider omits `tokenSource` and `apiKeySource` entirely, so this is a second gate. |
| `account["subscriptionType"]` | a plan name such as `"Claude Max"` (observed for a saved login), or absent | Informational only. A `setup-token` env token carries only `user:inference`, so no plan is reported; do not require it. |
| `SystemMessage.data["apiKeySource"]` (`subtype == "init"`) | the four values documented on `SystemInitData`; `"none"` was observed for this route | A per-turn session observation, not proof of OAuth: `"none"` also covers bearer tokens, profiles, and cloud providers. |

These values were measured against Claude Code 2.1.332. The SDK types
`tokenSource` and `apiProvider` as open strings, so re-check them on the CLI
version you pin instead of treating the table as a permanent guarantee.

### What a rejected token looks like

With the environment scrubbed and `CLAUDE_CONFIG_DIR` empty, a rejected token
cannot silently continue on another credential: there is no second credential
to use. Measured on 2.1.332 with fabricated invalid tokens, the turn ends after
one request:

- `receive_response()` yields a `ResultMessage` with `is_error=True` and
  `api_error_status=401`; `result` describes the failure, for example
  `"Failed to authenticate. API Error: 401 OAuth access token is invalid."`.
- No exception is raised and no assistant text is produced.
- `subtype` is still `"success"`, so check `is_error` rather than `subtype`.
- The `system/init` message for that session reported
  `apiKeySource: "none"`.

This shows the isolated route fails instead of producing a successful result.
It does not show whether the CLI would retry with another credential if one
were present, which is why the environment and config-directory isolation
matter. A genuinely expired or revoked token could not be minted here; the
server rejects an invalid one with the same 401 class.

These are configuration observations the CLI computes when it starts, not
validated credentials. An expired or revoked token still reports the same
`tokenSource`, and no request has been made, so the field says which
credential was selected, not that it works. A result's estimated cost is also
not evidence of the billing route. Missing metadata is unknown, never safe:
fail closed in that case too. For example, to cross-check the init frame on
every turn:

```python
from claude_agent_sdk import SystemMessage

if isinstance(message, SystemMessage) and message.subtype == "init":
    if message.data.get("apiKeySource") not in (None, "none"):
        raise CredentialRouteError("session switched to an API key")
```

### Make the CLI refuse fallbacks

The check above gates your first request. `forceLoginMethod` passed through
`ClaudeAgentOptions.settings` is not an enforcement layer: measured on CLI
2.1.332, a session with `forceLoginMethod: "claudeai"` still started and
reported `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, and `apiKeyHelper`
sources. The OAuth-token route also started unchanged under the same setting.

To have the CLI itself refuse a fallback, including one caused by a credential
that expires later, deploy managed settings (an administrator-controlled
source) with:

```json
{
  "forceLoginMethod": "claudeai",
  "allowedProviders": ["anthropic"]
}
```

Per the CLI documentation, managed `forceLoginMethod` blocks
`ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `apiKeyHelper`, and a saved
Console API key at startup, and restricts the session to a claude.ai account
credential; it applies to the Agent SDK on Claude Code v2.1.212 or later. It
does not block a cloud provider: measured on 2.1.332, a Bedrock session started
with the setting present and reported `apiProvider: "bedrock"`. Managed
`allowedProviders` blocks Bedrock, Vertex, Foundry, Claude Platform on AWS,
Mantle, gateways, and custom endpoints, and requires Claude Code v2.1.285 or
later.

Managed settings could not be deployed in this environment, so the blocking
behavior above is taken from the CLI documentation rather than measured here.
What was measured is that the flag-layer `--settings` value does not enforce
it.

### Version requirements

- `get_server_info()` returns the initialize response as the CLI sends it, so
  `account` is available whenever the CLI reports it. It was present on Claude
  Code 2.1.332, including with no credential at all; confirm it on the CLI you
  pin. The SDK does not type the object, so read it with `.get()` and fail
  closed when it is missing.
- `forceLoginMethod` applies to Agent SDK sessions on Claude Code 2.1.212+.
- `allowedProviders` requires Claude Code 2.1.285+.
- Do not combine this route with `--bare`: bare mode does not read
  `CLAUDE_CODE_OAUTH_TOKEN`.

## ClaudeSDKClient

`ClaudeSDKClient` supports bidirectional, interactive conversations with Claude
Code. See [src/claude_agent_sdk/client.py](src/claude_agent_sdk/client.py).

Unlike `query()`, `ClaudeSDKClient` additionally enables **custom tools** and **hooks**, both of which can be defined as Python functions.

### Custom Tools (as In-Process SDK MCP Servers)

A **custom tool** is a Python function that you can offer to Claude, for Claude to invoke as needed.

Custom tools are implemented in-process MCP servers that run directly within your Python application, eliminating the need for separate processes that regular MCP servers require.

For an end-to-end example, see [MCP Calculator](examples/mcp_calculator.py).

#### Creating a Simple Tool

```python
from claude_agent_sdk import tool, create_sdk_mcp_server, ClaudeAgentOptions, ClaudeSDKClient

# Define a tool using the @tool decorator
@tool("greet", "Greet a user", {"name": str})
async def greet_user(args):
    return {
        "content": [
            {"type": "text", "text": f"Hello, {args['name']}!"}
        ]
    }

# Create an SDK MCP server
server = create_sdk_mcp_server(
    name="my-tools",
    version="1.0.0",
    tools=[greet_user]
)

# Use it with Claude. allowed_tools pre-approves the tool so it runs
# without a permission prompt; it does not control tool availability.
options = ClaudeAgentOptions(
    mcp_servers={"tools": server},
    allowed_tools=["mcp__tools__greet"]
)

async with ClaudeSDKClient(options=options) as client:
    await client.query("Greet Alice")

    # Extract and print response
    async for msg in client.receive_response():
        print(msg)
```

#### Benefits Over External MCP Servers

- **No subprocess management** - Runs in the same process as your application
- **Better performance** - No IPC overhead for tool calls
- **Simpler deployment** - Single Python process instead of multiple
- **Easier debugging** - All code runs in the same process
- **Type safety** - Direct Python function calls with type hints

#### Migration from External Servers

```python
# BEFORE: External MCP server (separate process)
options = ClaudeAgentOptions(
    mcp_servers={
        "calculator": {
            "type": "stdio",
            "command": "python",
            "args": ["-m", "calculator_server"]
        }
    }
)

# AFTER: SDK MCP server (in-process)
from my_tools import add, subtract  # Your tool functions

calculator = create_sdk_mcp_server(
    name="calculator",
    tools=[add, subtract]
)

options = ClaudeAgentOptions(
    mcp_servers={"calculator": calculator}
)
```

#### Mixed Server Support

You can use both SDK and external MCP servers together:

```python
options = ClaudeAgentOptions(
    mcp_servers={
        "internal": sdk_server,      # In-process SDK server
        "external": {                # External subprocess server
            "type": "stdio",
            "command": "external-server"
        }
    }
)
```

### Hooks

A **hook** is a Python function that the Claude Code _application_ (_not_ Claude) invokes at specific points of the Claude agent loop. Hooks can provide deterministic processing and automated feedback for Claude. Read more in [Intercept and control agent behavior with hooks](https://platform.claude.com/docs/en/agent-sdk/hooks).

For more examples, see examples/hooks.py.

#### Example

```python
from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, HookMatcher

async def check_bash_command(input_data, tool_use_id, context):
    tool_name = input_data["tool_name"]
    tool_input = input_data["tool_input"]
    if tool_name != "Bash":
        return {}
    command = tool_input.get("command", "")
    block_patterns = ["foo.sh"]
    for pattern in block_patterns:
        if pattern in command:
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": f"Command contains invalid pattern: {pattern}",
                }
            }
    return {}

options = ClaudeAgentOptions(
    allowed_tools=["Bash"],
    hooks={
        "PreToolUse": [
            HookMatcher(matcher="Bash", hooks=[check_bash_command]),
        ],
    }
)

async with ClaudeSDKClient(options=options) as client:
    # Test 1: Command with forbidden pattern (will be blocked)
    await client.query("Run the bash command: ./foo.sh --help")
    async for msg in client.receive_response():
        print(msg)

    print("\n" + "=" * 50 + "\n")

    # Test 2: Safe command that should work
    await client.query("Run the bash command: echo 'Hello from hooks example!'")
    async for msg in client.receive_response():
        print(msg)
```

## Types

See [src/claude_agent_sdk/types.py](src/claude_agent_sdk/types.py) for complete type definitions:

- `ClaudeAgentOptions` - Configuration options
- `AssistantMessage`, `UserMessage`, `SystemMessage`, `ResultMessage` - Message types
- `TextBlock`, `ToolUseBlock`, `ToolResultBlock` - Content blocks

## Error Handling

```python
from claude_agent_sdk import (
    ClaudeSDKError,      # Base error
    CLINotFoundError,    # Claude Code not installed
    CLIConnectionError,  # Connection issues
    ProcessError,        # Process failed
    ResultError,         # Run ended with an error result (subclass of ProcessError)
    CLIJSONDecodeError,  # JSON parsing issues
)

try:
    async for message in query(prompt="Hello"):
        pass
except CLINotFoundError:
    print("Please install Claude Code")
except ResultError as e:
    # The CLI reported a terminal error result (also yielded as the final
    # ResultMessage) and exited. Structured fields are on the exception.
    print(f"Run failed: {e.subtype=} {e.terminal_reason=} {e.api_error_status=}")
    print(e.result or e.errors)
except ProcessError as e:
    print(f"Process failed with exit code: {e.exit_code}")
except CLIJSONDecodeError as e:
    print(f"Failed to parse response: {e}")
```

See [src/claude_agent_sdk/\_errors.py](src/claude_agent_sdk/_errors.py) for all error types.

## Available Tools

See the [Claude Code documentation](https://code.claude.com/docs/en/settings#tools-available-to-claude) for a complete list of available tools.

## Examples

See [examples/quick_start.py](examples/quick_start.py) for a complete working example.

See [examples/streaming_mode.py](examples/streaming_mode.py) for comprehensive examples involving `ClaudeSDKClient`. You can even run interactive examples in IPython from [examples/streaming_mode_ipython.py](examples/streaming_mode_ipython.py).

## Migrating from Claude Code SDK

If you're upgrading from the Claude Code SDK (versions < 0.1.0), please see the [CHANGELOG.md](CHANGELOG.md#010) for details on breaking changes and new features, including:

- `ClaudeCodeOptions` → `ClaudeAgentOptions` rename
- Merged system prompt configuration
- Explicit settings control
- New programmatic subagents and session forking features

## Development

If you're contributing to this project, run the initial setup script to install git hooks:

```bash
./scripts/initial-setup.sh
```

This installs a pre-push hook that runs lint checks before pushing, matching the CI workflow. To skip the hook temporarily, use `git push --no-verify`.

### Building Wheels Locally

To build wheels with the bundled Claude Code CLI:

```bash
# Install build dependencies
pip install build twine

# Build wheel with bundled CLI
python scripts/build_wheel.py

# Build with specific version
python scripts/build_wheel.py --version 0.1.4

# Build with specific CLI version
python scripts/build_wheel.py --cli-version 2.0.0

# Clean bundled CLI after building
python scripts/build_wheel.py --clean

# Skip CLI download (use existing)
python scripts/build_wheel.py --skip-download
```

The build script:

1. Downloads Claude Code CLI for your platform
2. Bundles it in the wheel
3. Builds both wheel and source distribution
4. Checks the package with twine

See `python scripts/build_wheel.py --help` for all options.

### Release Workflow

The package is published to PyPI via the GitHub Actions workflow in `.github/workflows/publish.yml`. To create a new release:

1. **Trigger the workflow** manually from the Actions tab with two inputs:
   - `version`: The package version to publish (e.g., `0.1.5`)
   - `claude_code_version`: The Claude Code CLI version to bundle (e.g., `2.0.0` or `latest`)

2. **The workflow will**:
   - Build platform-specific wheels for macOS, Linux, and Windows
   - Bundle the specified Claude Code CLI version in each wheel
   - Build a source distribution
   - Publish all artifacts to PyPI
   - Create a release branch with version updates
   - Open a PR to main with:
     - Updated `pyproject.toml` version
     - Updated `src/claude_agent_sdk/_version.py`
     - Updated `src/claude_agent_sdk/_cli_version.py` with bundled CLI version
     - Auto-generated `CHANGELOG.md` entry

3. **Review and merge** the release PR to update main with the new version information

The workflow tracks both the package version and the bundled CLI version separately, allowing you to release a new package version with an updated CLI without code changes.

## License and terms

Use of this SDK is governed by Anthropic's [Commercial Terms of Service](https://www.anthropic.com/legal/commercial-terms), including when you use it to power products and services that you make available to your own customers and end users, except to the extent a specific component or dependency is covered by a different license as indicated in that component's LICENSE file.
