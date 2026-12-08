"""Inputs for review and fix phases."""

from collections.abc import Mapping
from pathlib import Path

from daydream.artifacts.session import artifact_session_active
from daydream.backends import Backend, InputTransport
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.prompt_budget import PreparedSanctionedInputs, prepare_sanctioned_inputs
from daydream.test_execution import (
    TestRecipe,
)
from daydream.workspace import WorkContext


def _prepare_existing_phase_inputs(
    backend: Backend,
    work: WorkContext,
    inputs: Mapping[str, Path | None],
    *,
    read_only: bool = False,
    capture_without_session: bool = False,
    required_inputs: Mapping[str, Path] | None = None,
) -> PreparedSanctionedInputs | None:
    """Capture existing named inputs and required inputs."""
    if not artifact_session_active() and not capture_without_session:
        return None
    captured = dict(inputs)
    return prepare_sanctioned_inputs(
        backend,
        work.repo,
        {**{label: path for label, path in captured.items() if path is not None and (
            path.is_file() or label == "diff" and backend.input_transport is InputTransport.DIFF_REFERENCE
        )}, **(required_inputs or {})},
        read_only=read_only,
    )


TEST_OUTPUT_TAIL_LINES = 100


def _tail_test_output(test_output: str) -> tuple[str, bool]:
    """Return ``(text, truncated)``: the last TEST_OUTPUT_TAIL_LINES lines when longer, else the full output."""
    lines = test_output.splitlines()
    if len(lines) > TEST_OUTPUT_TAIL_LINES:
        return "\n".join(lines[-TEST_OUTPUT_TAIL_LINES:]), True
    return test_output, False



def _git_branch(cwd: Path) -> str:
    """Return the current branch name, or empty text when detection fails."""
    try:
        name = GitRepo(cwd).current_branch()
    except GitError:
        return ""
    return name or ""


def append_extended_facts(prompt: str, recipe: TestRecipe | None) -> str:
    """Append the host-owned resolved-test-recipe block to *prompt*; ``None`` leaves it byte-identical."""
    if recipe is None:
        return prompt
    return f"{prompt}\n\n{render_test_recipe_block(recipe)}"


def render_test_recipe_block(recipe: TestRecipe) -> str:
    """Render resolved argv, package cwd, runner/interpreter, and required-suite facts.

    Targeted passes never satisfy required suites. These facts do not relax review
    restrictions on installation, downloads, or environment repair.
    """
    command_value = recipe.command.value
    command = (
        " ".join(command_value)
        if isinstance(command_value, tuple) and command_value
        else "unresolved (no test command is configured)"
    )
    suites = ", ".join(recipe.declared) if recipe.declared else "none declared"
    candidate = ""
    if recipe.candidate is not None:
        candidate = (
            "\n- Candidate check (proposed from the package manifest, NOT the "
            f"authoritative command): `{' '.join(recipe.candidate.argv)}`"
        )
    return (
        'TEST RECIPE (host-resolved facts for this run -- the answer to "what do '
        'we run", nothing more):\n'
        f"- Authoritative command: `{command}`\n"
        f"- Package working directory (relative to the worktree): `{recipe.package.cwd_relative}`\n"
        f"- Runner: `{recipe.package.runner or 'unresolved'}`\n"
        f"- Interpreter: `{recipe.package.interpreter or 'unresolved'}`\n"
        f"- Declared required suites: {suites}"
        f"{candidate}\n"
        "A passed targeted check (a `-k` selector, a single file) never satisfies a declared "
        "required suite; only a passing run of the authoritative command does. Review turns "
        "still do not install dependencies, download packages, or repair the environment."
    )
