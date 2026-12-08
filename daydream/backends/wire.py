"""Lenient Pydantic primitives shared by the CLI adapters' native wire models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError, WrapValidator

if TYPE_CHECKING:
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
