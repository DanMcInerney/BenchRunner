"""Single immutable `TrialContext`, its sole `ContextVar`, and explicit env instantiation.

Replaces scattered ambient `ContextVar` globals across `dataset`, `roles`,
`parallelism`, `runner`, and `engine` with one explicit, frozen execution
context propagated through `engine`, `benchmark`, `episode`, `server`, and
`SimPool` worker processes.
"""

from __future__ import annotations

import contextlib
import contextvars
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .parallelism import TrialScope
    from .resources import ResourceLease
    from .roles import _RoleScope
    from .types import Env

_UNSET: Any = object()


@dataclass(frozen=True)
class TrialContext:
    """Immutable per-trial execution context carrying data root, repeat, cancellation, deadline, lease, and scopes."""

    data_dir: Path | None = None
    repeat: int = 0
    cancel: threading.Event | None = None
    deadline: float | None = None
    lease: ResourceLease | None = None
    role_scope: _RoleScope | None = None
    trial_scope: TrialScope | Any = None

    def __post_init__(self) -> None:
        if self.data_dir is not None:
            object.__setattr__(self, "data_dir", Path(self.data_dir).expanduser())
        object.__setattr__(self, "repeat", int(self.repeat))

    @property
    def cancel_event(self) -> threading.Event | None:
        """Primary cancellation event for wait/sleep hooks (`self.cancel`, falling back to `trial_scope.cancel`)."""
        if self.cancel is not None:
            return self.cancel
        scope_cancel = getattr(self.trial_scope, "cancel", None)
        return scope_cancel if isinstance(scope_cancel, threading.Event) else None

    @property
    def is_cancelled(self) -> bool:
        """True if either `self.cancel` or `self.trial_scope.cancel` is set."""
        return self.cancelled()

    def remaining_s(self) -> float | None:
        """Remaining wall-clock budget in seconds, or `None` when unbounded."""
        return None if self.deadline is None else max(0.0, self.deadline - time.monotonic())

    def expired(self) -> bool:
        """True when `self.deadline` has elapsed."""
        return self.deadline is not None and time.monotonic() >= self.deadline

    def cancelled(self) -> bool:
        """True if either `self.cancel` or `self.trial_scope.cancel` has been triggered."""
        if self.cancel is not None and self.cancel.is_set():
            return True
        scope_cancel = getattr(self.trial_scope, "cancel", None)
        return scope_cancel is not None and bool(scope_cancel.is_set())

    def with_updates(self, **changes: Any) -> TrialContext:
        """Return a new immutable `TrialContext` with `changes` applied."""
        if not changes:
            return self
        return replace(self, **changes)


# The ONE and ONLY `ContextVar` in all of `src/benchrunner/`.
_CURRENT_TRIAL_CONTEXT: contextvars.ContextVar[TrialContext | None] = contextvars.ContextVar(
    "benchrunner_trial_context",
    default=None,
)


def current_trial_context() -> TrialContext | None:
    """Return the active `TrialContext` for the current execution context, or `None`."""
    return _CURRENT_TRIAL_CONTEXT.get()


@contextlib.contextmanager
def using_trial_context(
    ctx: TrialContext | Any | None = _UNSET,
    /,
    **updates: Any,
) -> Iterator[TrialContext | None]:
    """Bind a `TrialContext` (or derive an updated copy from the active one) for the current scope.

    - `using_trial_context(ctx)`: binds `ctx` directly (`None` clears the active context).
    - `using_trial_context(ctx, repeat=1)`: binds `(ctx or TrialContext()).with_updates(repeat=1)`.
    - `using_trial_context(data_dir=root)`: updates the active context (or fresh `TrialContext`) with `data_dir=root`.
    - `using_trial_context()`: no-op yielding the current context.
    """
    if ctx is _UNSET:
        if not updates:
            yield _CURRENT_TRIAL_CONTEXT.get()
            return
        base = _CURRENT_TRIAL_CONTEXT.get() or TrialContext()
        target: TrialContext | None = base.with_updates(**updates)
    elif ctx is None:
        target = TrialContext().with_updates(**updates) if updates else None
    else:
        if not isinstance(ctx, TrialContext):
            raise TypeError(f"using_trial_context expected TrialContext or None, got {type(ctx).__name__}")
        target = ctx.with_updates(**updates) if updates else ctx

    token = _CURRENT_TRIAL_CONTEXT.set(target)
    try:
        yield target
    finally:
        _CURRENT_TRIAL_CONTEXT.reset(token)


def instantiate_env(make_env: Callable[[], Env], ctx: TrialContext | None = None) -> Env:
    """Build an environment with the trial context bound for the duration of construction."""
    active = current_trial_context()
    if active is not None and (ctx is None or ctx is active):
        return make_env()
    with using_trial_context(ctx or TrialContext()):
        return make_env()


__all__ = [
    "TrialContext",
    "current_trial_context",
    "instantiate_env",
    "using_trial_context",
]
