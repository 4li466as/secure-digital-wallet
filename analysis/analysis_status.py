"""Per-component status records shared by every integration adapter."""
from __future__ import annotations

from typing import Any

OK = "ok"
UNAVAILABLE = "unavailable"
SKIPPED = "skipped"
NO_FACES = "no_faces"
ERROR = "error"

STATES = (OK, UNAVAILABLE, SKIPPED, NO_FACES, ERROR)


def make(
    name: str,
    state: str,
    *,
    elapsed_ms: float | None = None,
    reason: str = "",
    model: str = "",
    device: str = "",
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one component record.  ``state`` is one of STATES."""
    if state not in STATES:
        state = ERROR
        reason = reason or f"unknown state {state!r}"
    return {
        "name": name,
        "state": state,
        "elapsed_ms": round(elapsed_ms, 1) if elapsed_ms is not None else None,
        "reason": reason,
        "model": model,
        "device": device,
        "data": data or {},
    }


def failed(name: str, exc: Exception, *, elapsed_ms: float | None = None) -> dict[str, Any]:
    return make(name, ERROR, elapsed_ms=elapsed_ms,
                reason=f"{type(exc).__name__}: {exc}")


def summary_state(components: list[dict[str, Any]]) -> str:
    states = {c.get("state") for c in components}
    if ERROR in states:
        return "partial"
    return "completed"
