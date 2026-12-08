"""Architectural anti-slop ratchets in scripts/check_architecture.py, driven through its CLI."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from vulture.utils import ExitCode

from scripts import check_architecture

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

_MAIN = "if __name__ == '__main__':\n"
# Clean shapes that must not trip any rule: validated Pydantic schemas, tagged dataclasses, TypedDicts,
# multi-impl Protocols, core code used only by a workspace package and allowlisted framework hooks.
_CLEAN = (
    "from dataclasses import dataclass\nfrom typing import ClassVar, Literal, Protocol, TypedDict\n"
    "from pydantic import BaseModel, model_validator\n"
    "class StrictPayload(BaseModel):\n    name: str\n"
    "    @model_validator(mode='after')\n    def _named(self) -> 'StrictPayload':\n        return self\n"
    "def called_by_workspace_package() -> int:\n    return 3\n"
    "PAYLOAD_SCHEMA = StrictPayload.model_json_schema()\n"
    "@dataclass(frozen=True)\nclass CleanResult:\n    status: Literal['ok'] = 'ok'\n    detail: str | None = None\n"
    "    TAG: ClassVar[str] = 'clean'\n"
    "class CleanRow(TypedDict):\n    key: str\n"
    "class MultiRunner(Protocol):\n    name: str\n    def execute(self) -> int: ...\n"
    "class AlphaRunner:\n    def __init__(self) -> None:\n        self.name = 'alpha'\n"
    "    def execute(self) -> int:\n        return 1\n"
    "class BetaRunner(AlphaRunner):\n    def execute(self) -> int:\n        return 2\n"
    "def use_all(runner: MultiRunner, row: CleanRow) -> tuple[object, ...]:\n"
    "    return (PAYLOAD_SCHEMA, CleanResult(), row, runner.execute())\n"
    f"{_MAIN}    use_all(AlphaRunner(), {{'key': 'a'}})\n    use_all(BetaRunner(), {{'key': 'b'}})\n"
)
_FILES = {
    "daydream/__init__.py": '__version__ = "0.1.0"\n',
    "daydream/clean.py": _CLEAN,
    "daydream/github_app.py": (
        "from http.server import BaseHTTPRequestHandler\nclass Handler(BaseHTTPRequestHandler):\n"
        "    def do_GET(self) -> None:\n        pass\n    def log_message(self, *args: object) -> None:\n        pass\n"
        # Only the named framework hooks are exempt; another unused override on the same module is not.
        "    def do_POST(self) -> None:\n        pass\n"
        f"{_MAIN}    print(Handler)\n"
    ),
    "daydream/big.py": (
        "def oversized() -> int:\n    total = 0\n" + "".join(f"    total += {idx}\n" for idx in range(62))
        + "    return total\n" + "".join(f"CONST_{idx} = {idx}\n" for idx in range(400)) + f"{_MAIN}    oversized()\n"
    ),
    "daydream/bad_schema.py": (
        "import copy\nimport jsonschema\nfrom pydantic import BaseModel\nclass Good(BaseModel):\n    name: str\n"
        "GOOD_SCHEMA = Good.model_json_schema()\nBAD_SCHEMA = {'type': 'object'}\n"
        "ALT_SCHEMA = dict(type='object')\nMERGED_SCHEMA = BAD_SCHEMA | {'additionalProperties': False}\n"
        f"COPIED_SCHEMA = copy.deepcopy(BAD_SCHEMA)\n{_MAIN}"
        "    print(jsonschema, GOOD_SCHEMA, BAD_SCHEMA, ALT_SCHEMA, MERGED_SCHEMA, COPIED_SCHEMA)\n"
    ),
    "daydream/models.py": (
        "from dataclasses import dataclass\nfrom typing import Optional, Protocol\n"
        "@dataclass\nclass OptionalSoup:\n    status: str\n    a: str | None = None\n"
        "    b: int | None = None\n    c: Optional[str] = None\n    d: None | float = None\n"
        "@dataclass\nclass TooManyFields:\n" + "".join(f"    f{idx}: int = {idx}\n" for idx in range(11))
        + "class SingleSeam(Protocol):\n    def only_one(self) -> int: ...\n"
        "class OneImpl:\n    def only_one(self) -> int:\n        return 1\n"
        f"{_MAIN}    print(OptionalSoup('x'), TooManyFields(), SingleSeam, OneImpl().only_one())\n"
    ),
    "daydream/_internal.py": f"def helper() -> int:\n    return 1\n{_MAIN}    helper()\n",
    "daydream/mod.py": (
        "def public_live() -> int:\n    return 1\ndef _private_only_tested() -> int:\n    return 2\n"
        f"def dead_but_tested() -> int:\n    return 3\n{_MAIN}    public_live()\n"
    ),
    "packages/pkg/src/pkg/__init__.py": (
        "from daydream.clean import called_by_workspace_package\nVALUE = called_by_workspace_package()\n"
        "def package_dead() -> int:\n    return 4\n"
    ),
    "tests/test_mod.py": (
        "import daydream._internal\nfrom daydream import __version__\nfrom daydream._internal import helper\n"
        "from daydream.mod import _private_only_tested, dead_but_tested, public_live\n"
        "from daydream.clean import StrictPayload\n"
    ),
}


def _check(root: Path, baseline: dict[str, object] | None) -> int:
    path = root / "baseline.json"
    if baseline is not None:
        path.write_text(json.dumps(baseline))
    return check_architecture.main(["--root", str(root), "--baseline", str(path)])


def test_every_ratchet_rejects_exactly_the_new_violations_with_remediation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    for rel, content in _FILES.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(content)
    assert _check(tmp_path, {}) == 1
    err = capsys.readouterr().err
    assert sorted(re.findall(r"^\[arch:[a-z-]+\] \S+?(?=:? )", err, re.MULTILINE)) == sorted([
        "[arch:file-loc] daydream/big.py", "[arch:function-loc] daydream/big.py::oversized",
        "[arch:jsonschema-import] daydream/bad_schema.py::jsonschema",
        *(f"[arch:raw-schema-dict] daydream/bad_schema.py::{name}"
          for name in ("BAD_SCHEMA", "ALT_SCHEMA", "MERGED_SCHEMA", "COPIED_SCHEMA")),
        "[arch:optional-soup-dataclass] daydream/models.py::OptionalSoup",
        "[arch:optional-soup-dataclass] daydream/models.py::TooManyFields",
        "[arch:single-impl-protocol] daydream/models.py::SingleSeam",
        "[arch:test-private-import] tests/test_mod.py::daydream.mod::_private_only_tested",
        "[arch:test-private-import] tests/test_mod.py::daydream._internal",
        "[arch:test-private-import] tests/test_mod.py::daydream._internal::helper",
        "[arch:vulture-prod-unused] daydream/mod.py::function::dead_but_tested",
        "[arch:vulture-prod-unused] daydream/mod.py::function::_private_only_tested",
        "[arch:vulture-prod-unused] daydream/github_app.py::method::do_POST",
        "[arch:vulture-prod-unused] packages/pkg/src/pkg/__init__.py::function::package_dead",
    ])
    for remediation in (check_architecture.REMEDIATION_FILE_LOC, check_architecture.REMEDIATION_FUNC_LOC,
                        check_architecture.REMEDIATION_SCHEMA, check_architecture.REMEDIATION_OPTIONAL_SOUP,
                        check_architecture.REMEDIATION_PROTOCOL, check_architecture.REMEDIATION_TEST_PRIVATE,
                        check_architecture.REMEDIATION_VULTURE_PROD):
        assert remediation in err
    # A legacy cap admits only its recorded size.
    assert _check(tmp_path, {"function_loc": {"daydream/big.py::oversized": 64}}) == 1
    assert "65 LOC grew above legacy baseline cap 64" in capsys.readouterr().err


def test_fails_closed_on_missing_tree_or_baseline_and_vulture_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _check(tmp_path, {}) == 2
    assert "[arch:error]" in capsys.readouterr().err
    (tmp_path / "daydream").mkdir()
    (tmp_path / "daydream/ok.py").write_text("X = 1\n")
    (tmp_path / "baseline.json").unlink()
    assert _check(tmp_path, None) == 2
    assert "baseline file not found" in capsys.readouterr().err

    class _FailingVulture:
        exit_code = ExitCode.InvalidInput

        def __init__(self, **_options: object) -> None:
            pass

        def scavenge(self, _paths: list[str]) -> None:
            pass

    monkeypatch.setattr(check_architecture, "Vulture", _FailingVulture)
    assert _check(tmp_path, {}) == 2
    assert "vulture scan failed" in capsys.readouterr().err
