"""Experimental interfaces for a host application that runs its own agent loop.

Nothing here is covered by the SDK's compatibility promise. These helpers rely
on Claude Code behavior that is observed, not documented (the transcript entry
shape, and continuing an imported conversation), so pin the Claude Code version
you test against and keep a contract test next to any use.

* :func:`single_inference` sends a host-owned conversation to the model once
  and returns the reply; no tool runs inside Claude Code.
* :func:`conversation_to_session_entries` and
  :func:`import_conversation_to_store` turn a Messages API conversation into
  session entries that Claude Code resumes.
"""

from .._internal.conversation_import import (
    conversation_to_session_entries,
    import_conversation_to_store,
    validate_conversation,
)
from .._internal.single_inference import (
    BOUNDARY_ENV,
    CONTINUATION_TEXT,
    DEFAULT_ENV,
    HostTool,
    InferenceBoundaryError,
    SingleInference,
    SingleInferenceError,
    single_inference,
)

__all__ = [
    "BOUNDARY_ENV",
    "CONTINUATION_TEXT",
    "DEFAULT_ENV",
    "HostTool",
    "InferenceBoundaryError",
    "SingleInference",
    "SingleInferenceError",
    "conversation_to_session_entries",
    "import_conversation_to_store",
    "single_inference",
    "validate_conversation",
]
