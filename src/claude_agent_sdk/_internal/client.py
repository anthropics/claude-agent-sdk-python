"""Internal client implementation."""

import json
import os
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
from dataclasses import asdict
from typing import Any

from ..types import (
    ClaudeAgentOptions,
    Message,
    _configure_can_use_tool,
    _hooks_to_internal_format,
)
from ._task_compat import current_loop, runs_in
from .message_parser import parse_message
from .query import Query, run_end_ceiling_ms, stamp_user_message
from .session_resume import (
    MaterializedResume,
    apply_materialized_options,
    build_mirror_batcher,
    materialize_resume_session,
)
from .session_store_validation import validate_session_store_options
from .transport import Transport
from .transport.subprocess_cli import SubprocessCLITransport, call_at_exit


class _StartedCLI:
    """The Claude Code a query started, for removing its resumed session's folder."""

    def __init__(self) -> None:
        # Set before connect() starts Claude Code.
        self.transport: Any = None
        # A forked process must leave its parent's folder alone.
        self._owner = os.getpid()

    def may_be_running(self) -> bool:
        """False only if Claude Code is known not to be running."""
        if self.transport is None:
            return False  # The query stopped before it made a transport.
        may_be_running = getattr(self.transport, "may_be_running", None)
        return may_be_running is None or bool(may_be_running())

    def watched(self) -> bool:
        """Whether _loop_watch watches the session's event loop. Then it removes the
        folder once Claude Code has exited."""
        return getattr(self.transport, "_after_exit", None) is not None

    def forked(self) -> bool:
        return os.getpid() != self._owner


def _clean_up_without_waiting(materialized: MaterializedResume) -> None:
    """Run ``materialized.cleanup()`` where nothing can be awaited.

    It ends in one step unless a removal needs a retry. Then the config folder, which
    holds the copy of the login, is removed here, and an empty folder around it may
    stay.
    """
    steps = materialized.cleanup().__await__()
    try:
        next(steps)
    except StopIteration:
        return
    except Exception:  # Such as anyio finding no event loop for the retry's sleep.
        pass
    else:
        steps.close()
    # Not imported at the top: the usual path above can run while Python exits, when
    # imports fail, and it doesn't need this.
    import shutil

    shutil.rmtree(materialized.config_dir, ignore_errors=True)


class InternalClient:
    """Internal client implementation."""

    def __init__(self) -> None:
        """Initialize the internal client."""

    async def process_query(
        self,
        prompt: str | AsyncIterable[dict[str, Any]],
        options: ClaudeAgentOptions,
        transport: Transport | None = None,
    ) -> AsyncIterator[Message]:
        """Process a query through transport and Query."""

        # Fail fast on invalid session_store option combinations before
        # spawning the subprocess.
        validate_session_store_options(options)
        loop = current_loop()

        # resume/continue + session_store: load the session from the store
        # into a temp CLAUDE_CONFIG_DIR for the subprocess to resume from.
        # Skipped when a custom transport was supplied — the materialized
        # options never reach a pre-constructed transport, so loading the
        # store and writing .credentials.json to a temp dir would be wasted.
        materialized = (
            await materialize_resume_session(options) if transport is None else None
        )
        cli = _StartedCLI()
        inner = self._process_query_inner(prompt, options, transport, materialized, cli)
        try:
            async for msg in inner:
                yield msg
        finally:
            # ``async for`` does NOT close its iterator when the loop body
            # raises (PEP 533 was deferred). Explicitly aclose the inner
            # generator first so its ``finally: await query.close()`` runs —
            # i.e. the subprocess is terminated — *before* we remove the temp
            # CLAUDE_CONFIG_DIR it is reading/writing.
            try:
                await inner.aclose()
            finally:
                # The temp dir holds a .credentials.json copy — remove it on
                # every exit path, including transport spawn failure before
                # the inner try/finally is reached.
                if materialized is not None:
                    if runs_in(loop):
                        await materialized.cleanup()
                    elif cli.forked():
                        pass  # The folder belongs to the parent process.
                    elif not cli.may_be_running():
                        _clean_up_without_waiting(materialized)
                    elif not cli.watched():
                        # The session wasn't closed and Claude Code may still run, so
                        # the folder stays while Python runs. Without it, Claude Code
                        # would lose its login and make the folder again. By the time
                        # Python exits, it has told Claude Code to stop. If connect()
                        # was stopped while starting Claude Code, its pid is unknown,
                        # but it has had no input.
                        call_at_exit(lambda: _clean_up_without_waiting(materialized))
                    # Otherwise _loop_watch removes it once Claude Code has exited.

    async def _process_query_inner(
        self,
        prompt: str | AsyncIterable[dict[str, Any]],
        options: ClaudeAgentOptions,
        transport: Transport | None,
        materialized: MaterializedResume | None,
        cli: _StartedCLI,
    ) -> AsyncGenerator[Message, None]:
        # Validate and configure permission settings (matching TypeScript SDK logic)
        configured_options = _configure_can_use_tool(options)

        if materialized is not None:
            configured_options = apply_materialized_options(
                configured_options, materialized
            )

        # Use provided transport or create subprocess transport
        if transport is not None:
            chosen_transport = transport
        else:
            chosen_transport = cli.transport = SubprocessCLITransport(
                prompt=prompt,
                options=configured_options,
            )

        # Connect transport
        await chosen_transport.connect()

        # Extract SDK MCP servers from configured options
        sdk_mcp_servers = {}
        if configured_options.mcp_servers and isinstance(
            configured_options.mcp_servers, dict
        ):
            for name, config in configured_options.mcp_servers.items():
                if isinstance(config, dict) and config.get("type") == "sdk":
                    sdk_mcp_servers[name] = config["instance"]  # type: ignore[typeddict-item]

        # Extract exclude_dynamic_sections and snapshot from the system prompt
        # for the initialize request (older CLIs ignore unknown initialize fields).
        exclude_dynamic_sections: bool | None = None
        system_prompt_snapshot: bool | None = None
        sp = configured_options.system_prompt
        if isinstance(sp, dict) and sp.get("type") == "preset":
            eds = sp.get("exclude_dynamic_sections")
            if isinstance(eds, bool):
                exclude_dynamic_sections = eds
        if isinstance(sp, dict) and sp.get("type") in ("preset", "custom"):
            snapshot = sp.get("snapshot")
            if isinstance(snapshot, bool):
                system_prompt_snapshot = snapshot

        # Convert agents to dict format for initialize request
        agents_dict = None
        if configured_options.agents:
            agents_dict = {
                name: {k: v for k, v in asdict(agent_def).items() if v is not None}
                for name, agent_def in configured_options.agents.items()
            }

        # Match ClaudeSDKClient.connect() — without this, query() ignores the env var
        initialize_timeout_ms = int(
            os.environ.get("CLAUDE_CODE_STREAM_CLOSE_TIMEOUT", "60000")
        )
        initialize_timeout = max(initialize_timeout_ms / 1000.0, 60.0)

        # Create Query to handle control protocol
        # Always use streaming mode internally (matching TypeScript SDK)
        # This ensures agents are always sent via initialize request
        query = Query(
            transport=chosen_transport,
            is_streaming_mode=True,  # Always streaming internally
            can_use_tool=configured_options.can_use_tool,
            hooks=_hooks_to_internal_format(configured_options.hooks)
            if configured_options.hooks
            else None,
            sdk_mcp_servers=sdk_mcp_servers,
            initialize_timeout=initialize_timeout,
            agents=agents_dict,
            exclude_dynamic_sections=exclude_dynamic_sections,
            system_prompt_snapshot=system_prompt_snapshot,
            skills=configured_options.skills,
            forward_subagent_text=configured_options.forward_subagent_text,
            ask_when_auto_mode_cannot_check=(
                configured_options.ask_when_auto_mode_cannot_check
            ),
            verbatim_prompts=configured_options.verbatim_prompts,
            run_end_ceiling_ms=run_end_ceiling_ms(configured_options.env),
        )

        if configured_options.session_store is not None:

            async def _on_mirror_error(key: Any, error: str) -> None:
                query.report_mirror_error(key, error)

            query.set_transcript_mirror_batcher(
                build_mirror_batcher(
                    store=configured_options.session_store,
                    materialized=materialized,
                    env=configured_options.env,
                    on_error=_on_mirror_error,
                    flush_mode=configured_options.session_store_flush,
                )
            )

        # If the app closes the loop without closing the session, _loop_watch removes
        # the resumed session's folder, with its copy of the login, after Claude Code
        # exits. (Tests replace the transport with mocks, which aren't Transports.)
        own_transport: Any = chosen_transport
        if (
            materialized is not None
            and transport is None
            and isinstance(chosen_transport, Transport)
        ):
            own_transport.call_after_exit_if_loop_closes(
                lambda: _clean_up_without_waiting(materialized)
            )

        loop = current_loop()
        try:
            # Start reading messages
            await query.start()

            # Always initialize to send agents via stdin (matching TypeScript SDK)
            await query.initialize()

            # Handle prompt input
            if isinstance(prompt, str):
                # For string prompts, write user message to stdin after initialize
                # (matching TypeScript SDK behavior)
                user_message = {
                    "type": "user",
                    "session_id": "",
                    "message": {"role": "user", "content": prompt},
                    "parent_tool_use_id": None,
                }
                await chosen_transport.write(
                    json.dumps(
                        stamp_user_message(
                            user_message, configured_options.verbatim_prompts
                        )
                    )
                    + "\n"
                )
                query.spawn_task(query.wait_for_result_and_end_input())
            elif isinstance(prompt, AsyncIterable):
                # Stream input in background for async iterables
                query.spawn_task(query.stream_input(prompt))

            # Yield parsed messages, skipping unknown message types
            async for data in query.receive_messages():
                message = parse_message(data)
                if message is not None:
                    yield message

        finally:
            # Not from another event loop, or with none running; see runs_in().
            if runs_in(loop):
                await query.close()
                query.close_receive_stream()
