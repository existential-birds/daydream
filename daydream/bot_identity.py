"""Dependency-free GitHub bot-login comparison shared by trust checks."""

from __future__ import annotations


def bot_login_matches(login: str | None, bot: str) -> bool:
    """Compare lowercased logins across the REST/GraphQL ``[bot]`` suffix difference."""
    return (login or "").removesuffix("[bot]").lower() == bot.removesuffix("[bot]").lower()
