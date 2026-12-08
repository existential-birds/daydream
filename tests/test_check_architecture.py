"""Architectural anti-slop ratchets in scripts/check_architecture.py, driven through its CLI."""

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
_MAIN = "if __name__ == '__main__':\n"


def _seed(root: Path, files: dict[str, str], *, empty_baseline: bool = True) -> Path:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    baseline = root / "scripts" / "architecture_baseline.json"
    baseline.parent.mkdir(parents=True, exist_ok=True)
    if empty_baseline:
        baseline.write_text(json.dumps(check_architecture.ScanSnapshot().to_json_dict()), encoding="utf-8")
    return baseline


def _check(root: Path, baseline: Path, *flags: str) -> int:
    return check_architecture.main(["--root", str(root), "--baseline", str(baseline), *flags])


def test_clean_pydantic_tagged_dataclass_multi_impl_protocol_and_framework_overrides_pass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Pydantic models with validators, tagged dataclasses, TypedDicts, multi-impl Protocols, core code
    called only by a workspace package, and allowlisted framework override hooks pass silently."""
    baseline = _seed(tmp_path, {
        "daydream/__init__.py": '__version__ = "0.1.0"\n',
        "daydream/clean.py": (
            "from dataclasses import dataclass\n"
            "from typing import ClassVar, Literal, Protocol, TypedDict\n"
            "from pydantic import BaseModel, model_validator\n\n"
            "class StrictPayload(BaseModel):\n"
            "    name: str\n\n"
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
            "    key: str\n\n"
            "class MultiRunner(Protocol):\n"
            "    name: str\n"
            "    def execute(self) -> int: ...\n\n"
            "class AlphaRunner:\n"
            "    def __init__(self) -> None:\n"
            "        self.name = 'alpha'\n"
            "    def execute(self) -> int:\n"
            "        return 1\n\n"
            "class BetaRunner(AlphaRunner):\n"
            "    def execute(self) -> int:\n"
            "        return 2\n\n"
            "def use_all(runner: MultiRunner, row: CleanRow) -> tuple[object, ...]:\n"
            "    return (PAYLOAD_SCHEMA, CleanResult(), row, runner.execute())\n\n"
            f"{_MAIN}    use_all(AlphaRunner(), {{'key': 'a'}})\n    use_all(BetaRunner(), {{'key': 'b'}})\n"
        ),
        "daydream/github_app.py": (
            "from http.server import BaseHTTPRequestHandler\n\n"
            "class Handler(BaseHTTPRequestHandler):\n"
            "    def do_GET(self) -> None:\n        pass\n\n"
            "    def log_message(self, *args: object) -> None:\n        pass\n\n"
            f"{_MAIN}    print(Handler)\n"
        ),
        "packages/pkg/src/pkg/__init__.py": (
            "from daydream.clean import called_by_workspace_package\n\nVALUE = called_by_workspace_package()\n"
        ),
        "tests/test_clean.py": "from daydream import __version__\nfrom daydream.clean import StrictPayload\n",
    })
    assert _check(tmp_path, baseline) == 0
    assert capsys.readouterr().err == ""


def test_every_ratchet_rejects_new_violations_with_remediation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    long_body = "\n".join(f"    total += {idx}" for idx in range(62))
    baseline = _seed(tmp_path, {
        "daydream/__init__.py": '__version__ = "0.1.0"\n',
        "daydream/big.py": (
            f"def oversized() -> int:\n    total = 0\n{long_body}\n    return total\n"
            + "\n".join(f"CONST_{idx} = {idx}" for idx in range(400)) + f"\n{_MAIN}    oversized()\n"
        ),
        "daydream/bad_schema.py": (
            "import copy\nimport jsonschema\nfrom pydantic import BaseModel\n"
            "class Good(BaseModel):\n    name: str\n"
            "GOOD_SCHEMA = Good.model_json_schema()\nBAD_SCHEMA = {'type': 'object'}\n"
            "ALT_SCHEMA = dict(type='object')\nMERGED_SCHEMA = BAD_SCHEMA | {'additionalProperties': False}\n"
            f"COPIED_SCHEMA = copy.deepcopy(BAD_SCHEMA)\n{_MAIN}"
            "    print(jsonschema, GOOD_SCHEMA, BAD_SCHEMA, ALT_SCHEMA, MERGED_SCHEMA, COPIED_SCHEMA)\n"
        ),
        "daydream/models.py": (
            "from dataclasses import dataclass\nfrom typing import Optional, Protocol\n\n"
            "@dataclass\nclass OptionalSoup:\n    status: str\n    a: str | None = None\n"
            "    b: int | None = None\n    c: Optional[str] = None\n    d: None | float = None\n\n"
            "@dataclass\nclass TooManyFields:\n" + "".join(f"    f{idx}: int = {idx}\n" for idx in range(11))
            + "\nclass SingleSeam(Protocol):\n    def only_one(self) -> int: ...\n\n"
            "class OneImpl:\n    def only_one(self) -> int:\n        return 1\n\n"
            f"{_MAIN}    print(OptionalSoup('x'), TooManyFields(), SingleSeam, OneImpl().only_one())\n"
        ),
        "daydream/_internal.py": f"def helper() -> int:\n    return 1\n{_MAIN}    helper()\n",
        "daydream/mod.py": (
            "def public_live() -> int:\n    return 1\n\ndef _private_only_tested() -> int:\n    return 2\n\n"
            f"def dead_but_tested() -> int:\n    return 3\n\n{_MAIN}    public_live()\n"
        ),
        # Only the named framework hooks are exempt; another unused override on the same module is not.
        "daydream/github_app.py": "class Handler:\n    def do_POST(self) -> None:\n        pass\n\nprint(Handler)\n",
        "packages/pkg/src/pkg/__init__.py": "def package_dead() -> int:\n    return 4\n",
        "tests/test_mod.py": (
            "import daydream._internal\nfrom daydream import __version__\nfrom daydream._internal import helper\n"
            "from daydream.mod import _private_only_tested, dead_but_tested, public_live\n"
        ),
    })
    assert _check(tmp_path, baseline) == 1
    err = capsys.readouterr().err
    assert set(_RULE_PREFIX_RE.findall(err)) == {
        "file-loc", "function-loc", "jsonschema-import", "raw-schema-dict", "optional-soup-dataclass",
        "single-impl-protocol", "test-private-import", "vulture-prod-unused",
    }
    expected = [
        "[arch:file-loc] daydream/big.py", "[arch:function-loc] daydream/big.py::oversized",
        "[arch:jsonschema-import] daydream/bad_schema.py::jsonschema",
        *(f"[arch:raw-schema-dict] daydream/bad_schema.py::{name}"
          for name in ("BAD_SCHEMA", "ALT_SCHEMA", "MERGED_SCHEMA", "COPIED_SCHEMA")),
        "[arch:optional-soup-dataclass] daydream/models.py::OptionalSoup",
        "[arch:optional-soup-dataclass] daydream/models.py::TooManyFields",
        "[arch:single-impl-protocol] daydream/models.py::SingleSeam",
        "[arch:test-private-import] tests/test_mod.py::daydream.mod::_private_only_tested",
        "[arch:test-private-import] tests/test_mod.py::daydream._internal: ",
        "[arch:test-private-import] tests/test_mod.py::daydream._internal::helper",
        "[arch:vulture-prod-unused] daydream/mod.py::function::dead_but_tested",
        "[arch:vulture-prod-unused] daydream/github_app.py::method::do_POST",
        "[arch:vulture-prod-unused] packages/pkg/src/pkg/__init__.py::function::package_dead",
        check_architecture.REMEDIATION_FILE_LOC, check_architecture.REMEDIATION_FUNC_LOC,
        check_architecture.REMEDIATION_SCHEMA, check_architecture.REMEDIATION_OPTIONAL_SOUP,
        check_architecture.REMEDIATION_PROTOCOL, check_architecture.REMEDIATION_TEST_PRIVATE,
        check_architecture.REMEDIATION_VULTURE_PROD,
    ]
    assert [line for line in expected if line not in err] == []
    assert "GOOD_SCHEMA" not in err
    assert "__version__" not in err


def test_baseline_caps_legacy_violations_and_shrink_refuses_growth(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Legacy caps admit the recorded state only; --shrink-baseline lowers or prunes and never grows."""
    def legacy(lines: int, *, schema: bool = False) -> str:
        body = "\n".join(f"    total += {idx}" for idx in range(lines))
        imports = "import jsonschema\n" if schema else ""
        return f"{imports}def big() -> int:\n    total = 0\n{body}\n    return total\n{_MAIN}    big()\n"

    baseline = _seed(tmp_path, {"daydream/legacy.py": legacy(68, schema=True)}, empty_baseline=False)
    assert _check(tmp_path, baseline, "--init-baseline") == 0
    assert _check(tmp_path, baseline, "--init-baseline") == 2
    assert _check(tmp_path, baseline) == 0
    before = baseline.read_text(encoding="utf-8")
    # Growing a capped function by one line, or adding a violation, fails without touching the baseline.
    (tmp_path / "daydream/legacy.py").write_text(legacy(69, schema=True), encoding="utf-8")
    assert _check(tmp_path, baseline, "--shrink-baseline") == 1
    assert "grew above legacy baseline cap" in capsys.readouterr().err
    (tmp_path / "daydream/legacy.py").write_text(legacy(68, schema=True), encoding="utf-8")
    (tmp_path / "daydream/extra.py").write_text("EXTRA_SCHEMA = {'type': 'object'}\nprint(EXTRA_SCHEMA)\n")
    assert _check(tmp_path, baseline, "--shrink-baseline") == 1
    assert baseline.read_text(encoding="utf-8") == before
    (tmp_path / "daydream/extra.py").unlink()
    # Shrink big() from 71 LOC to 64 LOC and drop the jsonschema import, then below the limit.
    (tmp_path / "daydream/legacy.py").write_text(legacy(61), encoding="utf-8")
    assert _check(tmp_path, baseline, "--shrink-baseline") == 0
    updated = json.loads(baseline.read_text(encoding="utf-8"))
    assert (updated["jsonschema_imports"], updated["function_loc"]) == ([], {"daydream/legacy.py::big": 64})
    (tmp_path / "daydream/legacy.py").write_text(legacy(1), encoding="utf-8")
    assert _check(tmp_path, baseline, "--shrink-baseline") == 0
    assert json.loads(baseline.read_text(encoding="utf-8"))["function_loc"] == {}


def test_fails_closed_on_missing_root_missing_baseline_conflicting_flags_and_vulture_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail closed with exit 2 on invalid root, absent baseline, conflicting flags, or Vulture errors."""
    baseline = _seed(tmp_path, {})
    assert _check(tmp_path, baseline, "--shrink-baseline") == 2
    assert "[arch:error]" in capsys.readouterr().err
    _seed(tmp_path, {"daydream/ok.py": "X = 1\n"})
    assert _check(tmp_path, tmp_path / "does-not-exist.json") == 2
    assert "baseline file not found" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc_info:
        check_architecture.main(["--root", str(tmp_path), "--init-baseline", "--shrink-baseline"])
    assert exc_info.value.code == 2

    class _FailingVulture:
        exit_code = ExitCode.InvalidInput

        def __init__(self, **_options: object) -> None:
            pass

        def scavenge(self, _paths: list[str]) -> None:
            pass

    monkeypatch.setattr(check_architecture, "Vulture", _FailingVulture)
    capsys.readouterr()
    assert _check(tmp_path, baseline) == 2
    assert "vulture scan failed" in capsys.readouterr().err
