"""Focused unit tests for the architectural anti-slop ratchets in scripts/check_architecture.py."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

import pytest
from vulture.utils import ExitCode

from scripts import check_architecture

if TYPE_CHECKING:
    from pathlib import Path

_RULE_PREFIX_RE = re.compile(r"\[arch:([a-z0-9-]+)\]")


def _seed_repo(root: Path, files: dict[str, str]) -> Path:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    baseline = root / "scripts" / "architecture_baseline.json"
    baseline.parent.mkdir(parents=True, exist_ok=True)
    return baseline


def _write_empty_baseline(baseline: Path) -> None:
    baseline.write_text(json.dumps(check_architecture.ScanSnapshot().to_json_dict()) + "\n", encoding="utf-8")


def _rules_in(stderr: str) -> set[str]:
    return set(_RULE_PREFIX_RE.findall(stderr))


def test_clean_pydantic_strict_model_tagged_dataclass_and_multi_impl_protocol_pass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Clean Pydantic v2 StrictModel (with a validator), tagged dataclass, TypedDict, multi-impl Protocol and
    core code called only by a workspace package pass with empty stderr."""
    baseline = _seed_repo(
        tmp_path,
        {
            "daydream/__init__.py": '__version__ = "0.1.0"\n',
            "daydream/clean.py": (
                "from dataclasses import dataclass\n"
                "from typing import ClassVar, Literal, Protocol, TypedDict\n"
                "from pydantic import BaseModel, ConfigDict, model_validator\n\n"
                "class StrictPayload(BaseModel):\n"
                "    model_config = ConfigDict(strict=True, extra='forbid')\n"
                "    name: str\n"
                "    count: int = 0\n\n"
                "    @model_validator(mode='after')\n"
                "    def _named(self) -> 'StrictPayload':\n"
                "        return self\n\n"
                "def called_by_workspace_package() -> int:\n"
                "    return 3\n\n"
                "PAYLOAD_SCHEMA = StrictPayload.model_json_schema()\n\n"
                "@dataclass(frozen=True)\n"
                "class CleanResult:\n"
                "    status: Literal['ok'] = 'ok'\n"
                "    detail: str | None = None\n"
                "    TAG: ClassVar[str] = 'clean'\n\n"
                "class CleanRow(TypedDict):\n"
                "    key: str\n"
                "    value: int\n\n"
                "class MultiRunner(Protocol):\n"
                "    name: str\n"
                "    def execute(self) -> int: ...\n\n"
                "class AlphaRunner:\n"
                "    def __init__(self) -> None:\n"
                "        self.name = 'alpha'\n"
                "    def execute(self) -> int:\n"
                "        return 1\n\n"
                "class BetaRunner:\n"
                "    def __init__(self) -> None:\n"
                "        self.name = 'beta'\n"
                "    def execute(self) -> int:\n"
                "        return 2\n\n"
                "def use_all(runner: MultiRunner, row: CleanRow) -> tuple[object, ...]:\n"
                "    return (PAYLOAD_SCHEMA, CleanResult(), row, runner.execute())\n\n"
                "if __name__ == '__main__':\n"
                "    use_all(AlphaRunner(), {'key': 'a', 'value': 1})\n"
                "    use_all(BetaRunner(), {'key': 'b', 'value': 2})\n"
            ),
            "packages/pkg/src/pkg/__init__.py": (
                "from daydream.clean import called_by_workspace_package\n\n"
                "VALUE = called_by_workspace_package()\n"
            ),
            "tests/test_clean.py": (
                "from daydream import __version__\n"
                "from daydream.clean import StrictPayload\n\n"
                "def test_ok() -> None:\n"
                "    assert __version__ and StrictPayload(name='x').name == 'x'\n"
            ),
        },
    )
    _write_empty_baseline(baseline)

    rc = check_architecture.main(["--root", str(tmp_path), "--baseline", str(baseline)])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""


def test_file_and_function_loc_ceilings_and_growth_rejection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject >450-LOC files, >60-LOC functions, and any 1-line growth above legacy caps."""
    long_body = "\n".join(f"    total += {idx}" for idx in range(62))
    big_file = (
        "def oversized() -> int:\n"
        "    total = 0\n"
        f"{long_body}\n"
        "    return total\n"
        + "\n".join(f"CONST_{idx} = {idx}" for idx in range(400))
        + "\nif __name__ == '__main__':\n    oversized()\n"
    )
    baseline = _seed_repo(tmp_path, {"daydream/big.py": big_file})
    _write_empty_baseline(baseline)

    rc = check_architecture.main(["--root", str(tmp_path), "--baseline", str(baseline)])
    err = capsys.readouterr().err
    assert rc == 1
    assert _rules_in(err) == {"file-loc", "function-loc"}
    assert "[arch:file-loc] daydream/big.py" in err
    assert "[arch:function-loc] daydream/big.py::oversized" in err
    assert check_architecture.REMEDIATION_FILE_LOC in err
    assert check_architecture.REMEDIATION_FUNC_LOC in err

    # Initialize baseline from current state, then verify growing by 1 line fails.
    baseline.unlink()
    assert check_architecture.main(["--root", str(tmp_path), "--baseline", str(baseline), "--init-baseline"]) == 0
    assert check_architecture.main(["--root", str(tmp_path), "--baseline", str(baseline)]) == 0

    grown = big_file.replace("    return total\n", "    total += 999\n    return total\n")
    (tmp_path / "daydream/big.py").write_text(grown, encoding="utf-8")
    rc_grown = check_architecture.main(["--root", str(tmp_path), "--baseline", str(baseline)])
    err_grown = capsys.readouterr().err
    assert rc_grown == 1
    assert _rules_in(err_grown) == {"file-loc", "function-loc"}
    assert "grew above legacy baseline cap" in err_grown


def test_bans_jsonschema_and_raw_schema_dicts_merges_and_deepcopy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Flag jsonschema imports, raw *_SCHEMA dicts, dict merges, and deepcopy; allow Pydantic."""
    baseline = _seed_repo(
        tmp_path,
        {
            "daydream/bad_schema.py": (
                "import copy\n"
                "import jsonschema\n"
                "from pydantic import BaseModel\n"
                "class Good(BaseModel):\n"
                "    name: str\n"
                "GOOD_SCHEMA = Good.model_json_schema()\n"
                "BAD_SCHEMA = {'type': 'object'}\n"
                "ALT_SCHEMA = dict(type='object')\n"
                "MERGED_SCHEMA = BAD_SCHEMA | {'additionalProperties': False}\n"
                "COPIED_SCHEMA = copy.deepcopy(BAD_SCHEMA)\n"
                "if __name__ == '__main__':\n"
                "    print(jsonschema, GOOD_SCHEMA, BAD_SCHEMA, ALT_SCHEMA, MERGED_SCHEMA, COPIED_SCHEMA)\n"
            )
        },
    )
    _write_empty_baseline(baseline)

    rc = check_architecture.main(["--root", str(tmp_path), "--baseline", str(baseline)])
    err = capsys.readouterr().err
    assert rc == 1
    assert _rules_in(err) == {"jsonschema-import", "raw-schema-dict"}
    assert "[arch:jsonschema-import] daydream/bad_schema.py::jsonschema" in err
    for name in ("BAD_SCHEMA", "ALT_SCHEMA", "MERGED_SCHEMA", "COPIED_SCHEMA"):
        assert f"[arch:raw-schema-dict] daydream/bad_schema.py::{name}" in err
    assert "GOOD_SCHEMA" not in err
    assert check_architecture.REMEDIATION_SCHEMA in err


def test_flags_optional_soup_dataclasses_and_single_impl_protocols(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Flag Optional-soup dataclasses and single-impl Protocols without flagging clean siblings."""
    baseline = _seed_repo(
        tmp_path,
        {
            "daydream/models.py": (
                "from dataclasses import dataclass\n"
                "from typing import Optional, Protocol\n\n"
                "@dataclass\n"
                "class OptionalSoup:\n"
                "    status: str\n"
                "    a: str | None = None\n"
                "    b: int | None = None\n"
                "    c: Optional[str] = None\n"
                "    d: None | float = None\n\n"
                "@dataclass\n"
                "class TooManyFields:\n"
                + "".join(f"    f{idx}: int = {idx}\n" for idx in range(11))
                + "\nclass SingleSeam(Protocol):\n"
                "    def only_one(self) -> int: ...\n\n"
                "class OneImpl:\n"
                "    def only_one(self) -> int:\n"
                "        return 1\n\n"
                "if __name__ == '__main__':\n"
                "    print(OptionalSoup('x'), TooManyFields(), SingleSeam, OneImpl().only_one())\n"
            )
        },
    )
    _write_empty_baseline(baseline)

    rc = check_architecture.main(["--root", str(tmp_path), "--baseline", str(baseline)])
    err = capsys.readouterr().err
    assert rc == 1
    assert _rules_in(err) == {"optional-soup-dataclass", "single-impl-protocol"}
    assert "[arch:optional-soup-dataclass] daydream/models.py::OptionalSoup" in err
    assert "[arch:optional-soup-dataclass] daydream/models.py::TooManyFields" in err
    assert "[arch:single-impl-protocol] daydream/models.py::SingleSeam" in err
    assert check_architecture.REMEDIATION_OPTIONAL_SOUP in err
    assert check_architecture.REMEDIATION_PROTOCOL in err


def test_bans_test_private_imports_and_prod_only_dead_code_shielded_by_tests(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject private _foo/submodule imports in tests/ and dead prod callables in core or packages."""
    baseline = _seed_repo(
        tmp_path,
        {
            "daydream/__init__.py": '__version__ = "0.1.0"\n',
            "daydream/_internal.py": "def helper() -> int:\n    return 1\nif __name__ == '__main__':\n    helper()\n",
            "daydream/mod.py": (
                "def public_live() -> int:\n"
                "    return 1\n\n"
                "def _private_only_tested() -> int:\n"
                "    return 2\n\n"
                "def dead_but_tested() -> int:\n"
                "    return 3\n\n"
                "if __name__ == '__main__':\n"
                "    public_live()\n"
            ),
            "packages/pkg/src/pkg/__init__.py": "def package_dead() -> int:\n    return 4\n",
            "tests/test_mod.py": (
                "import daydream._internal\n"
                "from daydream import __version__\n"
                "from daydream._internal import helper\n"
                "from daydream.mod import _private_only_tested, dead_but_tested, public_live\n\n"
                "def test_all() -> None:\n"
                "    assert (__version__, daydream._internal, helper(), public_live(), "
                "_private_only_tested(), dead_but_tested())\n"
            ),
        },
    )
    _write_empty_baseline(baseline)

    rc = check_architecture.main(["--root", str(tmp_path), "--baseline", str(baseline)])
    err = capsys.readouterr().err
    assert rc == 1
    assert _rules_in(err) == {"test-private-import", "vulture-prod-unused"}
    assert "[arch:test-private-import] tests/test_mod.py::daydream.mod::_private_only_tested" in err
    assert "[arch:test-private-import] tests/test_mod.py::daydream._internal" in err
    assert "[arch:test-private-import] tests/test_mod.py::daydream._internal::helper" in err
    assert "__version__" not in err
    assert "[arch:vulture-prod-unused] daydream/mod.py::function::dead_but_tested" in err
    assert "[arch:vulture-prod-unused] packages/pkg/src/pkg/__init__.py::function::package_dead" in err
    assert check_architecture.REMEDIATION_TEST_PRIVATE in err
    assert check_architecture.REMEDIATION_VULTURE_PROD in err


def test_shrink_baseline_prunes_and_lowers_caps_but_refuses_growth(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--shrink-baseline lowers ceilings and drops resolved entries; never adds or grows."""
    body_70 = "\n".join(f"    total += {idx}" for idx in range(68))
    baseline = _seed_repo(
        tmp_path,
        {
            "daydream/legacy.py": (
                "import jsonschema\n"
                "def big() -> int:\n"
                "    total = 0\n"
                f"{body_70}\n"
                "    return total\n"
                "if __name__ == '__main__':\n"
                "    print(jsonschema, big())\n"
            )
        },
    )
    assert check_architecture.main(["--root", str(tmp_path), "--baseline", str(baseline), "--init-baseline"]) == 0
    assert check_architecture.main(["--root", str(tmp_path), "--baseline", str(baseline), "--init-baseline"]) == 2
    capsys.readouterr()

    # Growing or adding a violation makes --shrink-baseline fail without modifying baseline.
    before_text = baseline.read_text(encoding="utf-8")
    (tmp_path / "daydream/extra.py").write_text("EXTRA_SCHEMA = {'type': 'object'}\nprint(EXTRA_SCHEMA)\n",
                                                encoding="utf-8")
    assert check_architecture.main(["--root", str(tmp_path), "--baseline", str(baseline), "--shrink-baseline"]) == 1
    assert baseline.read_text(encoding="utf-8") == before_text
    (tmp_path / "daydream/extra.py").unlink()
    capsys.readouterr()

    # Shrink big() from 71 LOC to 64 LOC and drop jsonschema import.
    body_61 = "\n".join(f"    total += {idx}" for idx in range(61))
    (tmp_path / "daydream/legacy.py").write_text(
        f"def big() -> int:\n    total = 0\n{body_61}\n    return total\nif __name__ == '__main__':\n    big()\n",
        encoding="utf-8",
    )
    assert check_architecture.main(["--root", str(tmp_path), "--baseline", str(baseline), "--shrink-baseline"]) == 0
    updated = json.loads(baseline.read_text(encoding="utf-8"))
    assert updated["jsonschema_imports"] == []
    assert updated["function_loc"]["daydream/legacy.py::big"] == 64

    # Shrink big() under 60 LOC -> entry is completely pruned from baseline.
    (tmp_path / "daydream/legacy.py").write_text(
        "def big() -> int:\n    return 1\nif __name__ == '__main__':\n    big()\n", encoding="utf-8"
    )
    assert check_architecture.main(["--root", str(tmp_path), "--baseline", str(baseline), "--shrink-baseline"]) == 0
    pruned = json.loads(baseline.read_text(encoding="utf-8"))
    assert pruned["function_loc"] == {}


def test_fails_closed_on_missing_root_missing_baseline_conflicting_flags_and_vulture_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail closed with exit 2 on invalid root, absent baseline, conflicting flags, or Vulture errors."""
    # 1. Mis-rooted --root with no daydream/ directory fails before shrinking baseline.
    baseline = tmp_path / "baseline.json"
    _write_empty_baseline(baseline)
    rc_bad_root = check_architecture.main(["--root", str(tmp_path), "--baseline", str(baseline), "--shrink-baseline"])
    assert rc_bad_root == 2
    assert "[arch:error]" in capsys.readouterr().err

    # 2. Missing baseline file produces structured stderr error instead of uncaught FileNotFoundError.
    _seed_repo(tmp_path, {"daydream/ok.py": "X = 1\n"})
    missing = tmp_path / "does-not-exist.json"
    rc_missing = check_architecture.main(["--root", str(tmp_path), "--baseline", str(missing)])
    assert rc_missing == 2
    assert "baseline file not found" in capsys.readouterr().err

    # 3. --init-baseline and --shrink-baseline are mutually exclusive.
    with pytest.raises(SystemExit) as exc_info:
        check_architecture.main(["--root", str(tmp_path), "--init-baseline", "--shrink-baseline"])
    assert exc_info.value.code == 2
    capsys.readouterr()

    # 4. Vulture scanner InvalidInput fails closed.
    class _FailingVulture:
        def __init__(self, *, verbose: bool = False, ignore_decorators: list[str] | None = None) -> None:
            _ = verbose, ignore_decorators
            self.exit_code = ExitCode.InvalidInput

        def scavenge(self, _paths: list[str], exclude: list[str] | None = None) -> None:
            _ = exclude

        def get_unused_code(self, *, min_confidence: int = 0) -> list[object]:
            _ = min_confidence
            return []

    monkeypatch.setattr(check_architecture, "Vulture", _FailingVulture)
    rc_vulture = check_architecture.main(["--root", str(tmp_path), "--baseline", str(baseline)])
    assert rc_vulture == 2
    assert "vulture scan failed" in capsys.readouterr().err
