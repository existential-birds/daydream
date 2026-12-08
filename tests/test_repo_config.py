
from typing import TYPE_CHECKING

import pytest

from daydream.repo_config import load_repo_config

if TYPE_CHECKING:
    from pathlib import Path


def test_repo_config_merges_dotfile_over_pyproject_and_rejects_invalid_settings(tmp_path: Path) -> None:
    """``.daydream.toml`` replaces only the keys it sets; an unknown key or wrong type fails the load."""
    (tmp_path / "pyproject.toml").write_text(
        '[tool.daydream]\nbackend = "claude"\n'
        '[tool.daydream.phases.review]\nmodel = "pyproject-review"\n'
        '[tool.daydream.improve]\nservice_roots = ["apps/*"]\n'
        '[tool.daydream.improve.service_groups]\ncore = ["apps/billing", "apps/catalog"]\n'
        "[tool.daydream.improve.github]\npublish_issues = true\n"
        '[tool.daydream.diagram]\nmin_branch_points = 6\nmode = "auto"\n'
        '[tool.daydream.workspace]\ncopy = [".env"]\n'
    )
    dotfile = tmp_path / ".daydream.toml"
    dotfile.write_text(
        "change_summary = true\nrisk = true\nretained_runs = 3\n"
        '[phases.fix]\nbackend = "codex"\n[diagram]\nmode = "off"\n'
        '[fix]\nscope_issue_filing = true\n'
        '[fix.supervisor]\nmode = "rules"\ndeny_globs = ["vendor/**"]\nbash_deny = ["rm -rf"]\n'
        "[fix.quality_gate]\nerosion_delta = 0\nverbosity_delta = 0.05\n"
    )

    config = load_repo_config(tmp_path)

    assert config.backend == "claude"
    assert {name: phase.model_dump(exclude_none=True) for name, phase in config.phases.items()} == {
        "review": {"model": "pyproject-review"}, "fix": {"backend": "codex"}}
    assert (config.change_summary, config.risk, config.fix.scope_issue_filing, config.retained_runs) == (
        True, True, True, 3)
    assert config.fix.supervisor.model_dump() == {"mode": "rules", "deny_globs": ["vendor/**"], "bash_deny": ["rm -rf"]}
    assert (config.fix.quality_gate.erosion_delta, config.fix.quality_gate.verbosity_delta) == (0.0, 0.05)
    assert config.improve.service_groups == {"core": ["apps/billing", "apps/catalog"]}
    assert config.improve.github.publish_issues is True
    assert (config.diagram.mode, config.diagram.min_branch_points) == ("off", 6)
    assert config.workspace.copy_paths == [".env"]

    for invalid, key in (("retained_runs = 0\n", "retained_runs"), ("risk = 1\n", "risk"),
                         ("precision_mode = true\n", "precision_mode"),
                         ('[diagram]\nmode = "both"\n', "diagram.mode")):
        dotfile.write_text(invalid)
        with pytest.raises(ValueError, match=rf"Invalid daydream settings(?s:.*){key}"):
            load_repo_config(tmp_path)
