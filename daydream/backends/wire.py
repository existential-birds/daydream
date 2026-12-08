"""Lenient Pydantic wire primitives and private files shared by the CLI adapters."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError, WrapValidator

if TYPE_CHECKING:
    from contextlib import AsyncExitStack

    from pydantic import ValidatorFunctionWrapHandler

T = TypeVar("T")


def _soft(value: object, handler: ValidatorFunctionWrapHandler) -> object:
    try:
        return handler(value)
    except ValidationError:
        return None


# A field that is None when its native value has the wrong shape, so one bad field never drops an event.
Soft = Annotated[T | None, WrapValidator(_soft)]


class Wire(BaseModel):
    """A frozen, non-coercing view of one native record; unknown native keys are ignored."""

    model_config = ConfigDict(strict=True, frozen=True)


def private_file(stack: AsyncExitStack, text: str, *, prefix: str, suffix: str) -> Path:
    """A closed private UTF-8 file removed when *stack* closes."""
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", prefix=prefix, suffix=suffix, delete=False) as handle:
        handle.write(text)
    path = Path(handle.name).absolute()
    stack.callback(path.unlink, missing_ok=True)
    return path
