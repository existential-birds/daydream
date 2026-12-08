"""Gate System 1 from host-owned environment flags; never from repository policy.

This module stays import-light: the client loads only when a flag enables it.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from daydream.config import system1_flag_enabled

if TYPE_CHECKING:
    from collections.abc import Mapping

    from daydream.system1 import System1Client


def resolve_system1_client(
    env: Mapping[str, str] | None = None, *, require_flag: str | None = None,
) -> System1Client | None:
    """A ready host-owned client when System 1 is enabled with an API key, else ``None``."""
    source = os.environ if env is None else env
    flags = ("DAYDREAM_SYSTEM1_ENABLED",) if require_flag is None else ("DAYDREAM_SYSTEM1_ENABLED", require_flag)
    if not all(system1_flag_enabled(source, flag) for flag in flags):
        return None
    from daydream.system1 import System1Client, System1Config  # noqa: PLC0415 -- load only when enabled

    config = System1Config.from_environment(source)
    return System1Client(config) if config.enabled and config.client.api_key else None


def resolve_system1_standalone_client(env: Mapping[str, str] | None = None, *, flag: str) -> System1Client | None:
    """A standalone client gated only by ``flag`` and ``OPENROUTER_API_KEY``."""
    source = os.environ if env is None else env
    if not system1_flag_enabled(source, flag):
        return None
    from daydream.system1 import System1Client, System1Config  # noqa: PLC0415 -- load only when enabled

    config = System1Config.from_environment(source)
    enabled = config.model_copy(update={"client": config.client.model_copy(update={"enabled": True})})
    return System1Client(enabled) if config.client.api_key else None
