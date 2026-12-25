"""Strict review-profile parsing and precedence: explicit path, environment, confined repository path, default."""
from typing import TYPE_CHECKING

import pytest

from daydream import review_profile as rp

if TYPE_CHECKING:
    from pathlib import Path


def _profile(body: str = "", *, source: str = "<string>") -> rp.ReviewProfile:
    return rp.parse_profile(f'schema_version = 1\nname = "p"\n{body}', source=source)


def test_invalid_profiles_fail_closed_naming_field_and_source() -> None:
    assert _profile("[pipeline]\nreview_wall_budget_s = 1200").digest != _profile().digest
    invalid = [(f"[pipeline]\n{field} = {value}", f"pipeline.{field}")
               for field in ("review_wall_budget_s", "reviewer_investigation_budget_s", "reviewer_tool_call_budget")
               for value in ("-1", "true")]
    invalid += [("bogus = 1", "unknown key `bogus`"), ("[pipeline\n", "TOML parse failure"),
                # A key of the replaced staged reviewer is an unknown key like any other.
                ("[pipeline]\nstructural_enabled = false", "unknown key `pipeline.structural_enabled`")]
    # Host invariants are unoverridable at the top level or inside a profile table.
    invalid += [(body, f"host-owned key `{where}` cannot be set by a profile")
                for field in ("backend", "model", "effort", "trust_mode", "egress", "harbor_judge_model", "skill_name",
                              "findings_schema", "verifier", "judge", "scoring", "gold", "system1", "decision_model",
                              "jev")
                for body, where in ((f'{field} = "x"', field),
                                    (f'[strategies.challenge]\n{field} = "x"', f"strategies.challenge.{field}"))]
    for body, named in invalid:
        with pytest.raises(rp.ProfileError) as error:
            _profile(body, source="/tmp/reviewer-profile.toml")
        assert (error.value.source, named in str(error.value), "/tmp/reviewer-profile.toml" in str(error.value)) == (
            "/tmp/reviewer-profile.toml", True, True)


def test_precedence_and_repo_confinement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("user", "repo"):
        (tmp_path / f"{name}.toml").write_text(f'schema_version = 1\nname = "{name}"\n'
                                              f'[strategies.challenge]\ncontent = "{name}"\nsource = "copied: a"')
    user, repo = str(tmp_path / "user.toml"), str(tmp_path / "repo.toml")
    monkeypatch.delenv("DAYDREAM_REVIEW_PROFILE", raising=False)
    assert rp.resolve_profile().source_kind == "default"
    resolved = rp.resolve_profile(repo_path=repo, repo_root=tmp_path)
    assert (resolved.name, resolved.source_kind) == ("repo", "repo")
    default = rp.build_default_profile().strategies
    discovery, challenge = default["discovery.generic_fallback"].content, default["challenge"].content
    for needle in ("Deliberate removals:", "local developer tooling", "group them into one design-level claim",
                   "On re-review"):
        assert needle in discovery
    for needle in ("intentionally deleted behavior", "local developer tooling", "consolidated design-level claim"):
        assert needle in challenge
    # An escaping repository value would expose host profile text to the model.
    for escaping in ("../evil.toml", "/etc/host-marker.toml"):
        with pytest.raises(rp.ProfileError, match="escapes the repository root"):
            rp.resolve_profile(repo_path=escaping, repo_root=tmp_path)
    monkeypatch.setenv("DAYDREAM_REVIEW_PROFILE", user)
    resolved = rp.resolve_profile(repo_path=repo)
    assert (resolved.name, resolved.source_kind) == ("user", "env")
    # An explicit path beats the environment; an unreadable or invalid one fails at its source without falling back.
    assert rp.resolve_profile(explicit_path=repo, repo_path=repo).source_kind == "explicit"
    (tmp_path / "bad.toml").write_text('schema_version = 1\nname = "bad"\nunknown = 1')
    for bad in ("bad.toml", "missing.toml"):
        with pytest.raises(rp.ProfileError, match=bad):
            rp.resolve_profile(explicit_path=str(tmp_path / bad), repo_path=repo)
