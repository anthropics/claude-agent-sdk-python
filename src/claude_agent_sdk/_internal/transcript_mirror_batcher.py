"""Batching layer between ``transcript_mirror`` stdout frames and a SessionStore.

The CLI subprocess emits ``{"type": "transcript_mirror", "filePath": ..., "entries": [...]}``
frames interleaved with normal SDK messages. The receive loop peels these off
and hands them to :class:`TranscriptMirrorBatcher.enqueue`, which accumulates
them and flushes to :meth:`SessionStore.append` either when a ``result``
message arrives (explicit flush) or when the pending buffer exceeds size
thresholds (eager background flush). This keeps adapter latency off the
hot path during model streaming.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import anyio

from ..types import SessionKey, SessionStore, SessionStoreEntry
from ._task_compat import TaskHandle, spawn_detached
from .session_store import file_path_to_session_key

logger = logging.getLogger(__name__)

# Eager-flush thresholds. Exported for tests.
MAX_PENDING_ENTRIES = 500
MAX_PENDING_BYTES = 1 << 20  # 1 MiB
SEND_TIMEOUT_SECONDS = 60.0
CANCELLATION_REPORT_TIMEOUT_SECONDS = 1.0

# Bounded retry for transient adapter failures. Backoff list length must be
# MAX_ATTEMPTS - 1 (one delay between each pair of attempts).
MIRROR_APPEND_MAX_ATTEMPTS = 3
MIRROR_APPEND_BACKOFF_S = (0.2, 0.8)


@dataclass
class _MirrorEntry:
    file_path: str
    entries: list[SessionStoreEntry]
    bytes: int


@dataclass
class TranscriptMirrorBatcher:
    """Accumulates ``transcript_mirror`` frames and flushes them to a store.

    ``enqueue`` is fire-and-forget; ``flush`` is async. The pending queue is
    bounded — when it exceeds ``max_pending_entries`` or ``max_pending_bytes``
    an eager flush fires in the background so memory stays flat during long
    turns where no ``result`` (and thus no explicit ``flush()``) arrives.

    Adapter failures are retried (``MIRROR_APPEND_MAX_ATTEMPTS`` attempts
    total) with short backoff; timeouts are not retried since the in-flight
    call may still land. Only after the final attempt fails is the batch
    dropped and reported via ``on_error``. Ordinary failures never raise —
    the local-disk transcript is already durable so the session can continue.
    Cancellation during an append leaves its write outcome unknown. Cancellation
    during a retry delay also interrupts the batch. Neither is retried.
    After releasing the lock, a best-effort error notification
    runs under a one-second deadline before the original cancellation propagates.
    Unattempted paths in that drain are also reported and are not retried.
    Adapters should dedupe by ``entry["uuid"]`` when present
    (some entry types lack a uuid) since a retried batch may partially
    overlap a prior partial write.
    """

    store: SessionStore
    projects_dir: str
    on_error: Callable[[SessionKey | None, str], Awaitable[None]]
    send_timeout: float = SEND_TIMEOUT_SECONDS
    max_pending_entries: int = MAX_PENDING_ENTRIES
    max_pending_bytes: int = MAX_PENDING_BYTES

    _pending: list[_MirrorEntry] = field(default_factory=list)
    _pending_entries: int = 0
    _pending_bytes: int = 0
    _flush_task: TaskHandle | None = None
    _lock: anyio.Lock = field(default_factory=anyio.Lock)

    def enqueue(self, file_path: str, entries: list[SessionStoreEntry]) -> None:
        """Buffer a frame; schedule an eager flush if thresholds are exceeded."""
        # Approximate wire size — one stringify per frame (not per entry) keeps
        # this cheap relative to the json.loads the transport already did.
        size = len(json.dumps(entries))
        self._pending.append(_MirrorEntry(file_path, entries, size))
        self._pending_entries += len(entries)
        self._pending_bytes += size
        if (
            self._pending_entries > self.max_pending_entries
            or self._pending_bytes > self.max_pending_bytes
        ):
            # Fire-and-forget on the current backend via the SDK's sniffio-
            # dispatched spawner; the lock in _drain() serializes against any
            # in-flight flush so append ordering holds. Ordinary failures
            # are reported without raising; cancellation still propagates.
            self._flush_task = spawn_detached(self._drain())

    async def flush(self) -> None:
        """Flush all pending entries, serialized after any in-flight eager flush."""
        await self._drain()

    async def close(self) -> None:
        """Final flush before teardown. Cancellation propagates.

        Shielded so the final batch still reaches the store when ``close()``
        runs under a cancelled scope (client disconnect / Ctrl+C at
        ``__aexit__``).
        """
        try:
            with anyio.CancelScope(shield=True):
                await self.flush()
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(f"[TranscriptMirrorBatcher] close flush failed: {e}")

    async def _drain(self) -> None:
        """Detach the pending buffer, await any prior flush, then send.

        Detaching happens before acquiring the lock so ``enqueue`` can keep
        accumulating into a fresh buffer while a prior flush is in flight.
        Ordinary adapter and ``on_error`` errors are caught and logged.
        Cancellation propagates after a bounded, shielded error notification.
        """
        items = self._pending
        self._pending = []
        self._pending_entries = 0
        self._pending_bytes = 0
        errors: list[tuple[SessionKey, str]] = []
        cancelled = False
        try:
            async with self._lock:
                if not items:
                    return
                try:
                    await self._do_flush(items, errors)
                except Exception as e:  # pragma: no cover - defensive
                    logger.error("[TranscriptMirrorBatcher] _do_flush raised: %s", e)
                    return
        except anyio.get_cancelled_exc_class():
            cancelled = True
            raise
        finally:
            if cancelled:
                try:
                    with anyio.move_on_after(
                        CANCELLATION_REPORT_TIMEOUT_SECONDS, shield=True
                    ) as scope:
                        await self._report_errors(errors)
                    if scope.cancelled_caught:
                        logger.error(
                            "[TranscriptMirrorBatcher] cancellation notification timed out"
                        )
                except anyio.get_cancelled_exc_class():
                    logger.error(
                        "[TranscriptMirrorBatcher] cancellation notification was cancelled"
                    )
            else:
                await self._report_errors(errors)

    async def _report_errors(self, errors: list[tuple[SessionKey, str]]) -> None:
        # Report after releasing the lock so callbacks cannot block later appends.
        for key, msg in errors:
            try:
                await self.on_error(key, msg)
            except Exception as cb_err:  # pragma: no cover - defensive
                logger.error(
                    "[TranscriptMirrorBatcher] on_error callback raised: %s",
                    cb_err,
                )

    async def _do_flush(
        self, items: list[_MirrorEntry], errors: list[tuple[SessionKey, str]]
    ) -> None:
        # Coalesce by file_path so each unique file gets one append per flush
        # instead of one per enqueued frame. dict preserves first-seen order;
        # entries within a path keep enqueue order.
        by_path: dict[str, list[SessionStoreEntry]] = {}
        for item in items:
            bucket = by_path.get(item.file_path)
            if bucket is not None:
                bucket.extend(item.entries)
            else:
                by_path[item.file_path] = list(item.entries)

        paths = iter(by_path.items())
        for file_path, entries in paths:
            if not entries:
                # Avoid creating phantom keys in adapters that touch storage
                # on append([]) — nothing to write.
                continue
            key = file_path_to_session_key(file_path, self.projects_dir)
            if key is None:
                logger.warning(
                    "[SessionStore] dropping mirror frame: filePath %s is not "
                    "under %s -- subprocess CLAUDE_CONFIG_DIR likely differs "
                    "from parent (custom env / container?)",
                    file_path,
                    self.projects_dir,
                )
                continue
            last_err: Exception | None = None
            succeeded = False
            for attempt in range(MIRROR_APPEND_MAX_ATTEMPTS):
                appending = False
                try:
                    if attempt > 0:
                        await anyio.sleep(MIRROR_APPEND_BACKOFF_S[attempt - 1])
                    appending = True
                    with anyio.fail_after(self.send_timeout):
                        await self.store.append(key, entries)
                    succeeded = True
                    break
                except TimeoutError as e:
                    # Don't retry on timeout: the cancel scope cancels the
                    # task but cancellation is best-effort for adapters
                    # wrapping non-cancellable I/O, so the in-flight call may
                    # still land — a retry would launch a concurrent
                    # duplicate. Also keeps worst-case lock hold at
                    # ~send_timeout rather than ~3×send_timeout + backoff.
                    last_err = e
                    logger.debug(
                        "[TranscriptMirrorBatcher] append timed out after "
                        "%.1fs for %s — not retrying",
                        self.send_timeout,
                        file_path,
                    )
                    break
                except anyio.get_cancelled_exc_class():
                    msg = (
                        "SessionStore.append() was cancelled; write outcome is unknown"
                        if appending
                        else "SessionStore.append() retries were cancelled; "
                        "batch completion is unknown"
                    )
                    logger.error(
                        "[TranscriptMirrorBatcher] flush cancelled for %s: %s",
                        file_path,
                        msg,
                    )
                    errors.append((key, msg))
                    for pending_path, pending_entries in paths:
                        if not pending_entries:
                            continue
                        pending_key = file_path_to_session_key(
                            pending_path, self.projects_dir
                        )
                        if pending_key is None:
                            continue
                        pending_msg = (
                            "SessionStore.append() was not attempted because "
                            "mirroring was cancelled"
                        )
                        logger.error(
                            "[TranscriptMirrorBatcher] flush cancelled for %s: %s",
                            pending_path,
                            pending_msg,
                        )
                        errors.append((pending_key, pending_msg))
                    raise
                except Exception as e:  # noqa: BLE001 - adapter is user code
                    last_err = e
                    logger.debug(
                        "[TranscriptMirrorBatcher] append attempt %d/%d failed "
                        "for %s: %s",
                        attempt + 1,
                        MIRROR_APPEND_MAX_ATTEMPTS,
                        file_path,
                        e,
                    )
            if not succeeded:
                logger.error(
                    "[TranscriptMirrorBatcher] flush failed for %s: %s",
                    file_path,
                    last_err,
                )
                errors.append((key, str(last_err)))
