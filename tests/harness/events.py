import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    from daydream.backends import AgentEvent
def of[E](evs: Sequence[AgentEvent], kind: type[E]) -> list[E]: return [e for e in evs if isinstance(e, kind)]
def one[E](evs: Sequence[AgentEvent], kind: type[E]) -> E: return next(e for e in evs if isinstance(e, kind))
def first[E](events: Sequence[AgentEvent], kind: type[E], code: str | None = None) -> E:
    return next(e for e in events if isinstance(e, kind) and (code is None or getattr(e, "code", None) == code))
def jsonl(*rows: dict[str, Any]) -> list[str]: return [json.dumps(row) for row in rows]
