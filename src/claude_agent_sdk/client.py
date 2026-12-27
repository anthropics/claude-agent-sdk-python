"""Claude SDK Client for interacting with Claude Code."""

import json
import os
from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import anyio

from . import Transport
from ._errors import CLIConnectionError
from ._internal.permissions import configure_can_use_tool

if TYPE_CHECKING:
    from ._internal.query import Query
    from ._internal.session_resume import MaterializedResume
from .types import (
    ClaudeAgentOptions,
    ContextUsageResponse,
    McpStatusResponse,
    Message,
    PermissionMode,
    ResultMessage,
    SDKControlReloadPluginsResponse,
    SDKControlSetPermissionModeResponse,
    SdkPluginConfig,
    _hooks_to_internal_format,
)

# How long receive_response() waits for a turn's result after an 'idle' that
# arrived inside that turn (some CLI versions send 'idle' just before the
# result).
_IDLE_RESULT_GRACE_S = 5.0


def _min_seconds(a: float | None, b: float) -> float:
    return b if a is None else min(a, b)


class ClaudeSDKClient:
    """
    Client for bidirectional, interactive conversations with Claude Code.

    This client provides full control over the conversation flow with support
    for streaming, interrupts, and dynamic message sending. For simple one-shot
    queries, consider using the query() function instead.

    Key features:
    - **Bidirectional**: Send and receive messages at any time
    - **Stateful**: Maintains conversation context across messages
    - **Interactive**: Send follow-ups based on responses
    - **Control flow**: Support for interrupts and session management

    When to use ClaudeSDKClient:
    - Building chat interfaces or conversational UIs
    - Interactive debugging or exploration sessions
    - Multi-turn conversations with context
    - When you need to react to Claude's responses
    - Real-time applications with user input
    - When you need interrupt capabilities

    When to use query() instead:
    - Simple one-off questions
    - Batch processing of prompts
    - Fire-and-forget automation scripts
    - When all inputs are known upfront
    - Stateless operations

    See examples/streaming_mode.py for full examples of ClaudeSDKClient in
    different scenarios.

    Caveat: As of v0.0.20, you cannot use a ClaudeSDKClient instance across
    different async runtime contexts (e.g., different trio nurseries or asyncio
    task groups). The client internally maintains a persistent anyio task group
    for reading messages that remains active from connect() until disconnect().
    This means you must complete all operations with the client within the same
    async context where it was connected. Ideally, this limitation should not
    exist.
    """

    def __init__(
        self,
        options: ClaudeAgentOptions | None = None,
        transport: Transport | None = None,
    ):
        """Initialize Claude SDK client.

        Args:
            options: Configuration for the session (defaults to
                `ClaudeAgentOptions()` if None).
            transport: Optional custom `Transport`. When provided it is used
                instead of the default subprocess transport, and the CLI-flag
                options in `options` are not applied to it; see `query()` for
                what the SDK does and does not configure on a custom transport.
        """
        if options is None:
            options = ClaudeAgentOptions()
        self.options = options
        self._custom_transport = transport
        self._transport: Transport | None = None
        self._query: Any | None = None
        # Captured at connect() so every prompt in a session is stamped
        # consistently, matching the value Query uses for streamed prompts.
        self._verbatim_prompts = False
        self._materialized: MaterializedResume | None = None

    async def connect(
        self, prompt: str | AsyncIterable[dict[str, Any]] | None = None
    ) -> None:
        """Connect to Claude with a prompt or message stream."""

        from ._internal.session_resume import materialize_resume_session
        from ._internal.session_store_validation import validate_session_store_options

        # Auto-connect with empty async iterable if no prompt is provided
        async def _empty_stream() -> AsyncIterator[dict[str, Any]]:
            # Never yields, but indicates that this function is an iterator and
            # keeps the connection open.
            # This yield is never reached but makes this an async generator
            return
            yield {}  # type: ignore[unreachable]

        # String prompts are sent via transport.write() below, so the transport
        # only needs an AsyncIterable (or an empty stream for None/str cases).
        actual_prompt = prompt if isinstance(prompt, AsyncIterable) else _empty_stream()

        # Fail fast on invalid session_store option combinations before
        # spawning the subprocess.
        validate_session_store_options(self.options)

        # resume/continue + session_store: load the session from the store
        # into a temp CLAUDE_CONFIG_DIR for the subprocess to resume from.
        # When materialized, override resume/continue/env on a copy of options
        # so the subprocess points at the temp dir; when None, fall through
        # to normal handling (fresh session or local-disk resume). Skipped
        # when a custom transport was supplied — the materialized options
        # never reach a pre-constructed transport, so loading the store and
        # writing .credentials.json to a temp dir would be wasted work.
        self._materialized = (
            await materialize_resume_session(self.options)
            if self._custom_transport is None
            else None
        )
        try:
            await self._connect_inner(prompt, actual_prompt)
        except BaseException:
            # If connect fails after the subprocess has spawned (e.g. at
            # query.initialize()), close the subprocess/read task *before*
            # removing the temp CLAUDE_CONFIG_DIR it points at. disconnect()
            # already orders close() → cleanup() and is None-safe for
            # pre-spawn failures, so reuse it here.
            await self.disconnect()
            raise

    async def _connect_inner(
        self,
        prompt: str | AsyncIterable[dict[str, Any]] | None,
        actual_prompt: AsyncIterable[dict[str, Any]],
    ) -> None:
        from ._internal.query import Query, run_end_ceiling_ms, stamp_user_message
        from ._internal.session_resume import (
            apply_materialized_options,
            build_mirror_batcher,
        )
        from ._internal.transport.subprocess_cli import SubprocessCLITransport

        # Validate and configure permission settings (matching TypeScript SDK logic)
        options = configure_can_use_tool(self.options)

        if self._materialized is not None:
            options = apply_materialized_options(options, self._materialized)

        # Use provided custom transport or create subprocess transport
        if self._custom_transport:
            self._transport = self._custom_transport
        else:
            self._transport = SubprocessCLITransport(
                prompt=actual_prompt,
                options=options,
            )
        await self._transport.connect()

        # Extract SDK MCP servers from options
        sdk_mcp_servers = {}
        if self.options.mcp_servers and isinstance(self.options.mcp_servers, dict):
            for name, config in self.options.mcp_servers.items():
                if isinstance(config, dict) and config.get("type") == "sdk":
                    sdk_mcp_servers[name] = config["instance"]  # type: ignore[typeddict-item]

        # Calculate initialize timeout from CLAUDE_CODE_STREAM_CLOSE_TIMEOUT env var if set
        # CLAUDE_CODE_STREAM_CLOSE_TIMEOUT is in milliseconds, convert to seconds
        initialize_timeout_ms = int(
            os.environ.get("CLAUDE_CODE_STREAM_CLOSE_TIMEOUT", "60000")
        )
        initialize_timeout = max(initialize_timeout_ms / 1000.0, 60.0)

        # Extract exclude_dynamic_sections and snapshot from the system prompt
        # for the initialize request (older CLIs ignore unknown initialize fields).
        exclude_dynamic_sections: bool | None = None
        system_prompt_snapshot: bool | None = None
        sp = self.options.system_prompt
        if isinstance(sp, dict) and sp.get("type") == "preset":
            eds = sp.get("exclude_dynamic_sections")
            if isinstance(eds, bool):
                exclude_dynamic_sections = eds
        if isinstance(sp, dict) and sp.get("type") in ("preset", "custom"):
            snapshot = sp.get("snapshot")
            if isinstance(snapshot, bool):
                system_prompt_snapshot = snapshot

        # Convert agents to dict format for initialize request
        agents_dict: dict[str, dict[str, Any]] | None = None
        if self.options.agents:
            agents_dict = {
                name: {k: v for k, v in asdict(agent_def).items() if v is not None}
                for name, agent_def in self.options.agents.items()
            }

        self._verbatim_prompts = self.options.verbatim_prompts

        # Create Query to handle control protocol
        self._query = Query(
            transport=self._transport,
            is_streaming_mode=True,  # ClaudeSDKClient always uses streaming mode
            can_use_tool=self.options.can_use_tool,
            hooks=_hooks_to_internal_format(self.options.hooks)
            if self.options.hooks
            else None,
            sdk_mcp_servers=sdk_mcp_servers,
            initialize_timeout=initialize_timeout,
            agents=agents_dict,
            exclude_dynamic_sections=exclude_dynamic_sections,
            system_prompt_snapshot=system_prompt_snapshot,
            skills=self.options.skills,
            forward_subagent_text=self.options.forward_subagent_text,
            ask_when_auto_mode_cannot_check=(
                self.options.ask_when_auto_mode_cannot_check
            ),
            verbatim_prompts=self._verbatim_prompts,
            run_end_ceiling_ms=run_end_ceiling_ms(self.options.env),
            read_until_idle=self.options.wait_for_background_agents,
        )

        if self.options.session_store is not None:
            q = self._query

            async def _on_mirror_error(key: Any, error: str) -> None:
                q.report_mirror_error(key, error)

            self._query.set_transcript_mirror_batcher(
                build_mirror_batcher(
                    store=self.options.session_store,
                    materialized=self._materialized,
                    env=self.options.env,
                    on_error=_on_mirror_error,
                    flush_mode=self.options.session_store_flush,
                )
            )

        # Start reading messages and initialize
        await self._query.start()
        await self._query.initialize()

        # If we have an initial prompt, send it
        if isinstance(prompt, str):
            message = {
                "type": "user",
                "message": {"role": "user", "content": prompt},
                "parent_tool_use_id": None,
                "session_id": "default",
            }
            message = self._query.track_prompt(
                stamp_user_message(message, self._verbatim_prompts)
            )
            await self._transport.write(json.dumps(message) + "\n")
        elif prompt is not None and isinstance(prompt, AsyncIterable):
            self._query.spawn_task(self._query.stream_input(prompt))

    async def receive_messages(self) -> AsyncIterator[Message]:
        """Receive all messages from Claude."""
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")

        from ._internal.message_parser import parse_message

        async for data in self._query.receive_messages():
            message = parse_message(data)
            if message is not None:
                yield message

    async def query(
        self, prompt: str | AsyncIterable[dict[str, Any]], session_id: str = "default"
    ) -> None:
        """
        Send a new request in streaming mode.

        Args:
            prompt: Either a string message or an async iterable of message dictionaries
            session_id: Session identifier for the conversation
        """
        if not self._query or not self._transport:
            raise CLIConnectionError("Not connected. Call connect() first.")

        from ._internal.query import stamp_user_message

        # Handle string prompts
        if isinstance(prompt, str):
            message = {
                "type": "user",
                "message": {"role": "user", "content": prompt},
                "parent_tool_use_id": None,
                "session_id": session_id,
            }
            message = self._query.track_prompt(
                stamp_user_message(message, self._verbatim_prompts)
            )
            await self._transport.write(json.dumps(message) + "\n")
        else:
            # Handle AsyncIterable prompts - stream them
            async for msg in prompt:
                # Ensure session_id is set on each message
                if "session_id" not in msg:
                    msg["session_id"] = session_id
                msg = self._query.track_prompt(
                    stamp_user_message(msg, self._verbatim_prompts)
                )
                await self._transport.write(json.dumps(msg) + "\n")

    async def interrupt(self) -> None:
        """Send interrupt signal (only works with streaming mode)."""
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        await self._query.interrupt()

    async def set_permission_mode(
        self, mode: PermissionMode
    ) -> SDKControlSetPermissionModeResponse | None:
        """Change permission mode during conversation (only works with streaming mode).

        Args:
            mode: The permission mode to set. Valid options:
                - 'default': CLI prompts for dangerous tools
                - 'acceptEdits': Auto-accept file edits
                - 'plan': Plan-only mode (no tool execution)
                - 'bypassPermissions': Allow all tools (use with caution)
                - 'dontAsk': Deny anything not pre-approved by allow rules
                - 'auto': A model classifier approves or denies each tool call

        Returns:
            ``{"mode": ...}`` with the mode now in effect, or ``None`` if Claude Code
            did not report a ``PermissionMode``, in which case the mode in effect is
            unknown. From Claude Code 2.1.319 on, the mode can differ from the one
            requested: if ``auto`` is requested while a model change is still being
            applied, and another mode is set before it finishes, the ``auto`` request
            succeeds with that other mode. So keep the returned mode, not the
            argument.

        Raises:
            Exception: If Claude Code refuses the mode, for example
                ``bypassPermissions`` in a session not started with it.

        Example:
            ```python
            async with ClaudeSDKClient() as client:
                # Start with default permissions
                await client.query("Help me analyze this codebase")
                # Read the whole reply first. While Claude is still working, a
                # mode change applies to this prompt too.
                async for message in client.receive_response():
                    print(message)

                # Review mode done, switch to auto-accept edits
                await client.set_permission_mode('acceptEdits')
                await client.query("Now implement the fix we discussed")
            ```
        """
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        result: (
            SDKControlSetPermissionModeResponse | None
        ) = await self._query.set_permission_mode(mode)
        return result

    async def set_model(self, model: str | None = None) -> None:
        """Change the AI model during conversation (only works with streaming mode).

        Args:
            model: The model to use, or None to use default. Examples:
                - 'claude-sonnet-5'
                - 'claude-opus-5'

        Example:
            ```python
            async with ClaudeSDKClient() as client:
                # Start with default model
                await client.query("Help me understand this problem")
                # Read the whole reply first. While Claude is still working, a
                # model change can apply to this prompt, or miss the next one.
                async for message in client.receive_response():
                    print(message)

                # Switch to a different model for implementation
                await client.set_model('claude-sonnet-5')
                await client.query("Now implement the solution")
            ```
        """
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        await self._query.set_model(model)

    async def rewind_files(self, user_message_id: str) -> None:
        """Rewind tracked files to their state at a specific user message.

        Requires `enable_file_checkpointing=True` to track file changes, and
        `extra_args={"replay-user-messages": None}` to receive UserMessage
        objects with `uuid` in the response stream.

        Args:
            user_message_id: UUID of the user message to rewind to. This should be
                the `uuid` field from a `UserMessage` received during the conversation.

        Example:
            ```python
            options = ClaudeAgentOptions(
                enable_file_checkpointing=True,
                extra_args={"replay-user-messages": None},
            )
            async with ClaudeSDKClient(options) as client:
                await client.query("Make some changes to my files")
                async for msg in client.receive_response():
                    if isinstance(msg, UserMessage) and msg.uuid:
                        checkpoint_id = msg.uuid  # Save this for later

                # Later, rewind to that point
                await client.rewind_files(checkpoint_id)
            ```
        """
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        await self._query.rewind_files(user_message_id)

    async def reconnect_mcp_server(self, server_name: str) -> None:
        """Reconnect a disconnected or failed MCP server (only works with streaming mode).

        Use this to retry connecting to an MCP server that failed to connect
        or was disconnected. Raises an exception if the reconnection fails.

        Args:
            server_name: The name of the MCP server to reconnect

        Example:
            ```python
            async with ClaudeSDKClient(options) as client:
                status = await client.get_mcp_status()
                for server in status.get("mcpServers", []):
                    if server["status"] == "failed":
                        await client.reconnect_mcp_server(server["name"])
            ```
        """
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        await self._query.reconnect_mcp_server(server_name)

    async def toggle_mcp_server(self, server_name: str, enabled: bool) -> None:
        """Enable or disable an MCP server (only works with streaming mode).

        Disabling a server disconnects it and removes its tools from the
        available tool set. Enabling a server reconnects it and makes its
        tools available again. Raises an exception on failure.

        Args:
            server_name: The name of the MCP server to toggle
            enabled: True to enable the server, False to disable it

        Example:
            ```python
            async with ClaudeSDKClient(options) as client:
                # Temporarily disable a server
                await client.toggle_mcp_server("my-server", enabled=False)
                await client.query("Do something without my-server tools")

                # Re-enable it later
                await client.toggle_mcp_server("my-server", enabled=True)
            ```
        """
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        await self._query.toggle_mcp_server(server_name, enabled)

    async def stop_task(self, task_id: str) -> None:
        """Stop a running task (only works with streaming mode).

        After this resolves, the CLI reports the task's end in the message
        stream as a `TaskUpdatedMessage` whose `status` is terminal (`"killed"`
        for a stopped task). A `TaskNotificationMessage` with status
        `"stopped"` may follow, but is sometimes suppressed, so clear the task
        id on a terminal status from either message (see `TERMINAL_TASK_STATUSES`).

        Args:
            task_id: The task ID from `TaskStartedMessage` (the `task_started`
                system message).

        Example:
            ```python
            async with ClaudeSDKClient() as client:
                await client.query("Start a long-running task")

                # Read task_id from the TaskStartedMessage, then:
                await client.stop_task("task-abc123")
                # A TaskUpdatedMessage with a terminal status follows
                # (a TaskNotificationMessage may too)
            ```
        """
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        await self._query.stop_task(task_id)

    async def reload_plugins(
        self,
        *,
        hold_on_cache_impact: bool = False,
        add_plugins: list[SdkPluginConfig] | None = None,
        refuse_if_busy: bool = False,
    ) -> SDKControlReloadPluginsResponse:
        """Reload plugins from disk (only works with streaming mode).

        Refreshes commands, agents, plugins, and MCP servers for the active
        session without restarting the subprocess.

        Args:
            hold_on_cache_impact: When ``True``, skip applying the reload if it
                would change the session's tool list while the prompt cache
                depends on that list. The response then carries ``held=True``
                and ``cache_impact`` describing what applying would change, and
                the session keeps its current plugins. Defaults to ``False``.
            add_plugins: Additional local plugins to load alongside existing
                ones (same shape as ``ClaudeAgentOptions.plugins``). Existing
                plugins remain loaded. A held or failed reload adds none of
                them.
            refuse_if_busy: When ``True``, refuse the reload with an error
                (``reload_plugins_busy``) if the session is currently busy
                rather than reloading mid-turn. Defaults to ``False``.

        Returns:
            ``SDKControlReloadPluginsResponse`` containing the refreshed
            ``commands``, ``agents``, ``plugins``, ``mcpServers``, and
            ``error_count`` (plus optional ``held`` and ``cache_impact`` when
            ``hold_on_cache_impact=True`` is checked by the CLI).

        Raises:
            CLIConnectionError: If the client is not connected.

        Example:
            ```python
            async with ClaudeSDKClient() as client:
                result = await client.reload_plugins(hold_on_cache_impact=True)
                if result.get("held"):
                    print("Reload held due to cache impact:", result["cache_impact"])
            ```
        """
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        result: SDKControlReloadPluginsResponse = await self._query.reload_plugins(
            hold_on_cache_impact=hold_on_cache_impact,
            add_plugins=add_plugins,
            refuse_if_busy=refuse_if_busy,
        )
        return result

    async def get_mcp_status(self) -> McpStatusResponse:
        """Get current MCP server connection status (only works with streaming mode).

        Queries the Claude Code CLI for the live connection status of all
        configured MCP servers.

        Returns:
            McpStatusResponse dictionary with an 'mcpServers' key containing
            a list of McpServerStatus entries. Each entry includes:
            - 'name': Server name (str)
            - 'status': Connection status ('connected', 'pending', 'failed',
              'needs-auth', 'disabled')
            - 'serverInfo': MCP server name/version (when connected)
            - 'error': Error message (when status is 'failed')
            - 'config': Server configuration (stdio/sse/http/sdk/claudeai-proxy)
            - 'scope': Configuration scope (e.g., project, user, local)
            - 'tools': List of tools provided by the server (when connected)

        Example:
            ```python
            async with ClaudeSDKClient(options) as client:
                status = await client.get_mcp_status()
                for server in status["mcpServers"]:
                    print(f"{server['name']}: {server['status']}")
                    if server["status"] == "failed":
                        print(f"  Error: {server.get('error')}")
            ```
        """
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        result: McpStatusResponse = await self._query.get_mcp_status()
        return result

    async def get_context_usage(self) -> ContextUsageResponse:
        """Get a breakdown of current context window usage by category.

        Returns the same data shown by the `/context` command in the CLI,
        including token counts per category, total usage, and detailed
        breakdowns of MCP tools, memory files, and agents.

        Returns:
            ContextUsageResponse dictionary with keys including:
            - 'categories': List of categories with name, tokens, color
            - 'totalTokens': Total tokens in context
            - 'maxTokens': Effective context limit
            - 'percentage': Percent of context used (0-100)
            - 'model': Model the usage is calculated for
            - 'mcpTools': Per-tool token breakdown for MCP servers
            - 'memoryFiles': Per-file token breakdown for CLAUDE.md files
            - 'agents': Per-agent token breakdown

        Example:
            ```python
            async with ClaudeSDKClient() as client:
                await client.query("Read this file")
                async for _ in client.receive_response():
                    pass

                usage = await client.get_context_usage()
                print(f"Using {usage['percentage']:.1f}% of context")
                for cat in usage['categories']:
                    print(f"  {cat['name']}: {cat['tokens']} tokens")
            ```
        """
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        result: ContextUsageResponse = await self._query.get_context_usage()
        return result

    async def get_server_info(self) -> dict[str, Any] | None:
        """Get server initialization info including available commands and output styles.

        Returns initialization information from the Claude Code server including:
        - Available commands (slash commands, system commands, etc.)
        - Current and available output styles
        - Server capabilities

        Returns:
            Dictionary with server info from the initialize response, or None
            while `connect()` is still in progress

        Example:
            ```python
            async with ClaudeSDKClient() as client:
                info = await client.get_server_info()
                if info:
                    print(f"Commands available: {len(info.get('commands', []))}")
                    print(f"Output style: {info.get('output_style', 'default')}")
            ```
        """
        if not self._query:
            raise CLIConnectionError("Not connected. Call connect() first.")
        # Return the initialization result that was already obtained during connect
        return getattr(self._query, "_initialization_result", None)

    async def receive_response(self) -> AsyncIterator[Message]:
        """
        Receive messages from Claude until and including a ResultMessage.

        This async iterator yields all messages in sequence and automatically terminates
        after yielding a ResultMessage (which indicates the response is complete).
        It's a convenience method over receive_messages() for single-response workflows.

        **Stopping Behavior:**
        - Yields each message as it's received
        - Terminates immediately after yielding a ResultMessage
        - The ResultMessage IS included in the yielded messages
        - If no ResultMessage is received, the iterator continues indefinitely

        With ``ClaudeAgentOptions.wait_for_background_agents`` set, the
        response goes on past a ResultMessage while Claude Code reports it is
        still busy (for example, a background sub-agent is running): the
        turns Claude runs when such work finishes, and their ResultMessages,
        are yielded too, until Claude reports that it is idle. See that option
        for when the wait ends.

        Yields:
            Message: Each message received (UserMessage, AssistantMessage, SystemMessage, ResultMessage)

        Example:
            ```python
            async with ClaudeSDKClient() as client:
                await client.query("What's the capital of France?")

                async for msg in client.receive_response():
                    if isinstance(msg, AssistantMessage):
                        for block in msg.content:
                            if isinstance(block, TextBlock):
                                print(f"Claude: {block.text}")
                    elif isinstance(msg, ResultMessage):
                        print(f"Cost: ${msg.total_cost_usd:.4f}")
                        # Iterator will terminate after this message
            ```

        Note:
            To collect all messages: `messages = [msg async for msg in client.receive_response()]`
            Without ``wait_for_background_agents`` the final message is always
            a ResultMessage. With it, the list can hold several and can end on
            another message. It can hold no ResultMessage at all if you call
            ``interrupt()`` between turns and then read what is left.
            Either way, ``disconnect()`` ends the list early, perhaps with no
            ResultMessage.
        """
        if self._query is not None and self._query.read_until_idle:
            async for message in self._receive_until_idle(self._query):
                yield message
            return
        async for message in self.receive_messages():
            yield message
            if isinstance(message, ResultMessage):
                return

    async def _receive_until_idle(self, query: "Query") -> AsyncIterator[Message]:
        """``receive_response()`` with ``wait_for_background_agents`` set.

        Ends:
        - at the first result, if the CLI reports no session state;
        - at a result that answers one of this call's prompts while another
          prompt is unanswered or queued (that one is the next call's);
        - at a result or an ``idle`` read between turns, once the CLI is idle.
          Other frames never end the wait, even while the state reads ``idle``
          (a finished shell's ``task_notification`` can arrive then);
        - 5 seconds after an ``idle``, if this call's own prompt has not started
          a turn by then. Its answer is then the next call's to read;
        - after ``interrupt()``, at an ``idle`` with no prompt outstanding, even
          if this call has read no result;
        - when a later prompt is sent, after this call has read its own
          answer (or once a result has been read, if the call began with no
          prompt outstanding);
        - at the end of the stream;
        - when ``CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS`` passes between turns.
          The clock restarts at each result, at each ``running`` and when the
          last tracked background agent finishes. It is off during a turn,
          while the CLI reports ``requires_action``, and while a background
          agent the reader saw start is still running.
        """
        from ._internal.message_parser import parse_message
        from ._internal.query import (
            is_host_only_frame,
            is_session_state_frame,
            queued_turn_count,
            run_end_ceiling_seconds,
            starts_main_turn,
        )

        ceiling = run_end_ceiling_seconds(self.options.env)

        def arm(seconds: float | None) -> float | None:
            return None if seconds is None else anyio.current_time() + seconds

        # waiting: a result was yielded and the CLI still reports it is busy.
        # turn_open: a turn started after that result and has not ended; its
        # result ends the wait, not an 'idle' ahead of it (some CLI versions
        # send 'idle' just before the result).
        # answered: this call has yielded the result of one of the app's
        # prompts. After that, or if no prompt was outstanding when the call
        # began, a prompt still unanswered is a later call's.
        # held_for_agent: the ceiling is off because a background agent the
        # reader saw start has not finished yet.
        waiting = turn_open = answered = held_for_agent = False
        had_own_prompt = query.unanswered_prompts > 0
        deadline: float | None = None

        def later_prompt_pending() -> bool:
            return (answered or not had_own_prompt) and query.unanswered_prompts > 0

        def between_turns() -> float | None:
            """The deadline for a wait between turns: none while the CLI
            waits for a permission answer or an elicitation, or while a
            background agent is still running; otherwise the ceiling, from
            now."""
            nonlocal held_for_agent
            held_for_agent = query.background_agents_running
            if held_for_agent or query.consumed_session_state == "requires_action":
                return None
            return arm(ceiling)

        while True:
            data = await query.receive_frame(
                deadline, later_prompt_pending if waiting else None
            )
            if data is None:
                if (
                    deadline is not None
                    and anyio.current_time() >= deadline
                    and query.background_agents_running
                ):
                    # A background agent started as the clock ran out: the
                    # ceiling does not cut one off (nor does Query's own,
                    # _end_run_at_ceiling).
                    deadline, held_for_agent = None, True
                    continue
                return  # end of stream, ceiling passed, or a new prompt was sent
            if is_session_state_frame(data):
                if not is_host_only_frame(data):
                    state_message = parse_message(data)
                    if state_message is not None:
                        yield state_message
                if waiting:
                    state = query.consumed_session_state
                    if state == "idle" and not turn_open:
                        if answered or query.unanswered_prompts == 0:
                            return
                        # This 'idle' is left over from a background turn: this
                        # call's own prompt has yet to start its turn.
                        deadline = arm(_min_seconds(ceiling, _IDLE_RESULT_GRACE_S))
                    elif state == "idle":
                        # The open turn's result should follow at once.
                        deadline = arm(_min_seconds(ceiling, _IDLE_RESULT_GRACE_S))
                    elif state == "requires_action":
                        # The CLI is waiting for a permission answer
                        # (can_use_tool) or an elicitation, which the ceiling
                        # must not cut off.
                        deadline = None
                    elif not turn_open:
                        deadline = between_turns()
                elif (
                    query.interrupted
                    and query.consumed_session_state == "idle"
                    and query.unanswered_prompts == 0
                ):
                    # interrupt() between turns stops the background agents,
                    # and the CLI then goes idle without another result.
                    return
                continue

            message = parse_message(data)
            if message is not None:
                yield message
            if isinstance(message, ResultMessage):
                answered = answered or query.last_result_answered_prompt
                state = query.consumed_session_state
                more_prompts = (
                    query.unanswered_prompts > 0 or queued_turn_count(data) > 0
                )
                if (
                    state is None
                    or (answered and more_prompts)
                    or (state == "idle" and not more_prompts)
                ):
                    return
                # Background work is owed a turn, or this call's own prompt
                # is still queued behind the turn that just ended.
                waiting, turn_open = True, False
                deadline = between_turns()
                if state == "idle" and not query.background_agents_running:
                    deadline = arm(_min_seconds(ceiling, _IDLE_RESULT_GRACE_S))
            elif waiting and starts_main_turn(data):
                turn_open, deadline = True, None
            elif (
                waiting
                and not turn_open
                and held_for_agent != query.background_agents_running
            ):
                # A background agent started or finished between turns. The
                # ceiling is off while one runs and starts over in full once
                # none is left, so the turn that handles it is not cut short.
                deadline = between_turns()

    async def disconnect(self) -> None:
        """Disconnect from Claude.

        Any SDK MCP tool call still running is cancelled first; a tool that
        does not react to cancellation (one blocked in a worker thread, say)
        is given up on after a grace period of a few seconds per server.

        With the built-in transport, Claude Code is then given 5 seconds to
        exit once its input is closed. If it is still running after that (still
        writing a reply, or waiting on background work), it is stopped, that
        work is lost, and a warning is logged. To let background sub-agents
        finish first, see ``ClaudeAgentOptions.wait_for_background_agents``.

        Claude Code is stopped even if this call is cancelled. The cancellation
        can then take about 10 seconds; cancelling again stops it at once.

        A loop still reading messages ends without an error. Messages that it
        has not read yet are dropped.
        """
        if self._query:
            await self._query.close()
            self._query.close_receive_stream()
            self._query = None
        self._transport = None
        if self._materialized is not None:
            await self._materialized.cleanup()
            self._materialized = None

    async def __aenter__(self) -> "ClaudeSDKClient":
        """Enter async context - automatically connects with empty stream for interactive use."""
        await self.connect()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        """Exit async context - always disconnects."""
        await self.disconnect()
        return False
