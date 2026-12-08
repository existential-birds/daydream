"""Architectural anti-slop AST ratchets and prod-only vulture gate (#2057).

Every check compares the live tree against ``scripts/architecture_baseline.json``
(8 tracked baseline surfaces across 7 guardrail categories):
  1. ``file_loc``: physical file LOC ceiling (<= 450) in ``daydream/``.
  2. ``function_loc``: function/method physical line span ``(end_lineno - lineno + 1)`` <= 60.
  3. ``jsonschema_imports`` & ``raw_schema_dicts``: ban new ``jsonschema`` imports and raw
     ``*_SCHEMA`` dicts / merges / builders in favor of Pydantic v2 ``.model_json_schema()``.
  4. ``optional_soup_dataclasses``: flag >10-field or >=4-Optional status dataclasses.
  5. ``single_impl_protocols``: flag single-implementation ``Protocol`` indirection.
  6. ``test_private_imports``: ban new ``from daydream... import _foo`` and private submodule
     imports in ``tests/``.
  7. ``vulture_prod_unused``: prod-only Vulture scan over callables, classes, imports, and
     unreachable code (exempting dataclass/Pydantic/TypedDict fields) so tests cannot shield
     dead production abstractions.

Legacy violations are capped at their recorded ceilings and may only shrink via
``--shrink-baseline``; any new or worsened violation fails with remediation text.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from vulture import Vulture
from vulture.utils import ExitCode

if TYPE_CHECKING:
    from collections.abc import Sequence

FILE_LOC_LIMIT = 450
FUNCTION_LOC_LIMIT = 60
DATACLASS_MAX_FIELDS = 10
DATACLASS_SOUP_OPTIONAL_MIN = 4
VULTURE_MIN_CONFIDENCE = 60

STATUS_TAG_FIELDS = frozenset({"status", "kind", "state", "mode"})
RAW_SCHEMA_BUILDERS = frozenset({"dict", "strict_object", "result_array_schema", "deepcopy"})
PROTOCOL_DUNDER_MEMBERS = frozenset(
    {"__call__", "__aiter__", "__anext__", "__enter__", "__exit__", "__aenter__", "__aexit__"}
)
VULTURE_PROD_TYPES = frozenset({"function", "class", "method", "import", "unreachable_code"})
ALLOWED_EXTERNAL_SEAM_PROTOCOLS = frozenset(
    {
        "daydream/backends/__init__.py::Backend",
        "daydream/backends/__init__.py::AgentEventStream",
        "daydream/observability/config.py::TraceExporterFactory",
    }
)
# Stdlib/third-party override hooks the framework calls by name, which vulture cannot see.
ALLOWED_FRAMEWORK_OVERRIDES = frozenset(
    {
        "daydream/github_app.py::method::do_GET",
        "daydream/github_app.py::method::log_message",
        "daydream/observability/runtime.py::method::on_end",
    }
)

REMEDIATION_FILE_LOC = "Split this module along cohesive domain boundaries so every file stays <= 450 LOC."
REMEDIATION_FUNC_LOC = "Extract cohesive helper functions so every function/method stays <= 60 LOC."
REMEDIATION_SCHEMA = "Define a Pydantic v2 StrictModel and use .model_json_schema()."
REMEDIATION_OPTIONAL_SOUP = (
    "Split into a tagged discriminated union (Literal[...] + exhaustive match + typing.assert_never)."
)
REMEDIATION_PROTOCOL = "Remove single-implementation Protocol indirection or allowlist a genuine external seam."
REMEDIATION_TEST_PRIVATE = "Test through the public API/contract instead of importing private _foo internals."
REMEDIATION_VULTURE_PROD = (
    "Delete dead production code or wire it into a live caller; tests must not shield unused prod symbols."
)


class ArchitectureCheckError(RuntimeError):
    """Fail-closed operational error (invalid root, missing baseline, or scanner failure)."""


@dataclass(frozen=True)
class Violation:
    """One ratchet failure with actionable agent remediation guidance."""

    rule: str
    location: str
    detail: str
    remediation: str


@dataclass(frozen=True)
class _ClassSurface:
    key: str
    name: str
    bases: frozenset[str]
    members: frozenset[str]
    is_protocol: bool


@dataclass
class ScanSnapshot:
    """Deterministic snapshot of all eight tracked architectural baseline surfaces."""

    file_loc: dict[str, int] = field(default_factory=dict)
    function_loc: dict[str, int] = field(default_factory=dict)
    jsonschema_imports: list[str] = field(default_factory=list)
    raw_schema_dicts: list[str] = field(default_factory=list)
    optional_soup_dataclasses: list[str] = field(default_factory=list)
    single_impl_protocols: list[str] = field(default_factory=list)
    test_private_imports: list[str] = field(default_factory=list)
    vulture_prod_unused: list[str] = field(default_factory=list)

    def to_json_dict(self) -> dict[str, object]:
        return {
            "file_loc": dict(sorted(self.file_loc.items())),
            "function_loc": dict(sorted(self.function_loc.items())),
            "jsonschema_imports": sorted(set(self.jsonschema_imports)),
            "raw_schema_dicts": sorted(set(self.raw_schema_dicts)),
            "optional_soup_dataclasses": sorted(set(self.optional_soup_dataclasses)),
            "single_impl_protocols": sorted(set(self.single_impl_protocols)),
            "test_private_imports": sorted(set(self.test_private_imports)),
            "vulture_prod_unused": sorted(set(self.vulture_prod_unused)),
        }

    @classmethod
    def from_json_dict(cls, raw: dict[str, object]) -> ScanSnapshot:
        return cls(
            file_loc=_parse_int_map(raw.get("file_loc", {})),
            function_loc=_parse_int_map(raw.get("function_loc", {})),
            jsonschema_imports=_parse_str_list(raw.get("jsonschema_imports", [])),
            raw_schema_dicts=_parse_str_list(raw.get("raw_schema_dicts", [])),
            optional_soup_dataclasses=_parse_str_list(raw.get("optional_soup_dataclasses", [])),
            single_impl_protocols=_parse_str_list(raw.get("single_impl_protocols", [])),
            test_private_imports=_parse_str_list(raw.get("test_private_imports", [])),
            vulture_prod_unused=_parse_str_list(raw.get("vulture_prod_unused", [])),
        )


def _parse_int_map(value: object) -> dict[str, int]:
    if not isinstance(value, dict):
        raise TypeError("baseline map entry must be a JSON object")
    out: dict[str, int] = {}
    for key, count in value.items():
        if not isinstance(key, str) or type(count) is not int:
            raise TypeError("baseline map entry must map strings to integers")
        out[key] = count
    return out


def _parse_str_list(value: object) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise TypeError("baseline list entry must be a list of strings")
    return sorted(set(value))


def _expr_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        return _expr_name(node.value)
    if isinstance(node, ast.Call):
        return _expr_name(node.func)
    return ""


def _is_none_expr(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _is_optional_annotation(node: ast.expr) -> bool:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return (
            _is_none_expr(node.left)
            or _is_none_expr(node.right)
            or _is_optional_annotation(node.left)
            or _is_optional_annotation(node.right)
        )
    if isinstance(node, ast.Subscript):
        base = _expr_name(node.value)
        if base == "Optional":
            return True
        if base == "Union":
            elts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            return any(_is_none_expr(elt) for elt in elts)
    return False


def _is_classvar_annotation(node: ast.expr) -> bool:
    return isinstance(node, ast.Subscript) and _expr_name(node.value) == "ClassVar"


def _is_schema_operand(node: ast.expr) -> bool:
    return (isinstance(node, ast.Name) and node.id.endswith("_SCHEMA")) or _is_raw_schema_rhs(node)


def _is_raw_schema_rhs(value: ast.expr) -> bool:
    if isinstance(value, ast.Dict):
        return True
    if isinstance(value, ast.Call):
        return _expr_name(value.func) in RAW_SCHEMA_BUILDERS
    if isinstance(value, ast.BinOp) and isinstance(value.op, ast.BitOr):
        return _is_schema_operand(value.left) or _is_schema_operand(value.right)
    return False


def _is_jsonschema_module(name: str | None) -> bool:
    return name is not None and (name == "jsonschema" or name.startswith("jsonschema."))


def _is_private_identifier(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _has_private_module_segment(module: str) -> bool:
    return any(_is_private_identifier(part) for part in module.split("."))


def _iter_python_files(root: Path, subdir: str) -> list[Path]:
    base = root / subdir
    if not base.is_dir():
        return []
    return sorted(base.rglob("*.py"))


def _workspace_dirs(root: Path, kind: str) -> list[Path]:
    """Core ``daydream/`` (or ``tests/``) plus every workspace package's ``src/`` (or ``tests/``)."""
    core = root / ("daydream" if kind == "src" else "tests")
    return [core, *sorted(path for path in root.glob(f"packages/*/{kind}") if path.is_dir())]


def _iter_workspace_files(root: Path, kind: str) -> list[Path]:
    return [path for base in _workspace_dirs(root, kind) for path in _iter_python_files(base, ".")]


class _FuncLocVisitor(ast.NodeVisitor):
    """Collect function/method physical line spans ``(end_lineno - lineno + 1)`` above ``FUNCTION_LOC_LIMIT``."""

    def __init__(self, rel: str) -> None:
        self._rel = rel
        self._stack: list[str] = []
        self._seen: Counter[str] = Counter()
        self.over_limit: dict[str, int] = {}

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._stack.append(node.name)
        self.generic_visit(node)
        self._stack.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if any(_expr_name(dec) == "overload" for dec in node.decorator_list):
            return
        self._stack.append(node.name)
        qual = ".".join(self._stack)
        self._seen[qual] += 1
        key = f"{self._rel}::{qual}" if self._seen[qual] == 1 else f"{self._rel}::{qual}#{self._seen[qual]}"
        loc = (node.end_lineno or node.lineno) - node.lineno + 1
        if loc > FUNCTION_LOC_LIMIT:
            self.over_limit[key] = loc
        self.generic_visit(node)
        self._stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)


def _self_attr_name(target: ast.expr) -> str | None:
    if (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "self"
        and not target.attr.startswith("_")
    ):
        return target.attr
    return None


def _init_self_attrs(func: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    attrs: set[str] = set()
    for node in ast.walk(func):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if name := _self_attr_name(target):
                    attrs.add(name)
        elif isinstance(node, ast.AnnAssign) and (name := _self_attr_name(node.target)):
            attrs.add(name)
    return attrs


def _class_surface(rel: str, node: ast.ClassDef) -> _ClassSurface:
    bases = frozenset(name for base in node.bases if (name := _expr_name(base)))
    members: set[str] = set()
    for stmt in node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not stmt.name.startswith("_") or stmt.name in PROTOCOL_DUNDER_MEMBERS:
                members.add(stmt.name)
            if stmt.name in {"__init__", "__post_init__"}:
                members.update(_init_self_attrs(stmt))
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and not stmt.target.id.startswith("_")
        ):
            members.add(stmt.target.id)
    return _ClassSurface(
        key=f"{rel}::{node.name}",
        name=node.name,
        bases=bases,
        members=frozenset(members),
        is_protocol="Protocol" in bases,
    )


def _is_optional_soup_dataclass(node: ast.ClassDef) -> bool:
    if not any(_expr_name(dec) == "dataclass" for dec in node.decorator_list):
        return False
    field_names: list[str] = []
    optional_count = 0
    for stmt in node.body:
        if not (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)):
            continue
        if _is_classvar_annotation(stmt.annotation):
            continue
        field_names.append(stmt.target.id)
        if _is_optional_annotation(stmt.annotation):
            optional_count += 1
    has_tag = any(name in STATUS_TAG_FIELDS for name in field_names)
    return len(field_names) > DATACLASS_MAX_FIELDS or (optional_count >= DATACLASS_SOUP_OPTIONAL_MIN and has_tag)


def _record_schema_assignment(rel: str, node: ast.Assign | ast.AnnAssign, snapshot: ScanSnapshot) -> None:
    if isinstance(node, ast.Assign):
        if not _is_raw_schema_rhs(node.value):
            return
        targets = [t.id for t in node.targets if isinstance(t, ast.Name) and t.id.endswith("_SCHEMA")]
    else:
        if node.value is None or not _is_raw_schema_rhs(node.value):
            return
        targets = [node.target.id] if isinstance(node.target, ast.Name) and node.target.id.endswith("_SCHEMA") else []
    for name in targets:
        snapshot.raw_schema_dicts.append(f"{rel}::{name}")


def _jsonschema_imports(rel: str, node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [f"{rel}::{alias.name}" for alias in node.names if _is_jsonschema_module(alias.name)]
    if isinstance(node, ast.ImportFrom) and _is_jsonschema_module(node.module):
        return [f"{rel}::{node.module}"]
    return []


def _scan_prod_node(rel: str, node: ast.AST, snapshot: ScanSnapshot, classes: list[_ClassSurface]) -> None:
    snapshot.jsonschema_imports.extend(_jsonschema_imports(rel, node))
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        _record_schema_assignment(rel, node, snapshot)
    elif isinstance(node, ast.ClassDef):
        classes.append(_class_surface(rel, node))
        if _is_optional_soup_dataclass(node):
            snapshot.optional_soup_dataclasses.append(f"{rel}::{node.name}")


def _concrete_members(classes: list[_ClassSurface]) -> list[tuple[_ClassSurface, set[str]]]:
    members_by_name: dict[str, set[str]] = {}
    for cls in classes:
        if not cls.is_protocol:
            members_by_name.setdefault(cls.name, set()).update(cls.members)
    result: list[tuple[_ClassSurface, set[str]]] = []
    for cls in classes:
        if not cls.is_protocol:
            expanded = set(cls.members)
            for base in cls.bases:
                expanded.update(members_by_name.get(base, ()))
            result.append((cls, expanded))
    return result


def _implements_protocol(proto: _ClassSurface, cls: _ClassSurface, expanded: set[str]) -> bool:
    return proto.name in cls.bases or (bool(proto.members) and proto.members.issubset(expanded))


def _find_single_impl_protocols(classes: list[_ClassSurface]) -> list[str]:
    concrete = _concrete_members(classes)
    flagged = [
        proto.key
        for proto in classes
        if proto.is_protocol
        and proto.key not in ALLOWED_EXTERNAL_SEAM_PROTOCOLS
        and sum(1 for cls, expanded in concrete if _implements_protocol(proto, cls, expanded)) <= 1
    ]
    return sorted(set(flagged))


def _is_daydream_module(name: str | None) -> bool:
    return name is not None and (name == "daydream" or name.startswith("daydream."))


def _private_imports_in_node(rel: str, node: ast.AST) -> set[str]:
    """Detect ``from daydream... import _foo`` and private ``daydream..._mod`` imports in ``tests/``."""
    found: set[str] = set()
    if isinstance(node, ast.Import):
        for alias in node.names:
            if _is_daydream_module(alias.name) and _has_private_module_segment(alias.name):
                found.add(f"{rel}::{alias.name}")
    elif isinstance(node, ast.ImportFrom) and _is_daydream_module(node.module) and node.module is not None:
        private_mod = _has_private_module_segment(node.module)
        for alias in node.names:
            if private_mod or _is_private_identifier(alias.name):
                found.add(f"{rel}::{node.module}::{alias.name}")
    return found


def _scan_test_private_imports(root: Path) -> list[str]:
    found: set[str] = set()
    for path in _iter_workspace_files(root, "tests"):
        rel = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            found.update(_private_imports_in_node(rel, node))
    return sorted(found)


def _scan_prod_vulture(root: Path) -> list[str]:
    # Workspace plugin packages are production code and callers of core, so they are scanned with it;
    # Pydantic validators run through their decorators, never by name.
    prod_dirs = _workspace_dirs(root, "src")
    resolved_root = root.resolve()
    scanner = Vulture(verbose=False, ignore_decorators=["@model_validator", "@field_validator"])
    scanner.scavenge([str(path) for path in prod_dirs])
    if scanner.exit_code not in (ExitCode.NoDeadCode, ExitCode.DeadCode):
        raise ArchitectureCheckError(f"prod-only vulture scan failed with exit code {scanner.exit_code}")
    entries: set[str] = set()
    for item in scanner.get_unused_code(min_confidence=VULTURE_MIN_CONFIDENCE):
        rel = Path(item.filename).resolve().relative_to(resolved_root).as_posix()
        entries.add(f"{rel}::{item.typ}::{item.name}")
    return sorted(entry for entry in entries if entry.split("::")[1] in VULTURE_PROD_TYPES
                  and entry not in ALLOWED_FRAMEWORK_OVERRIDES)


def scan_repository(root: Path) -> ScanSnapshot:
    """Scan ``daydream/``, ``tests/`` and each workspace package's ``src/`` and ``tests/`` for all eight surfaces."""
    if not (root / "daydream").is_dir():
        raise ArchitectureCheckError(f"repository root {root} has no daydream/ package directory")
    snapshot = ScanSnapshot()
    classes: list[_ClassSurface] = []
    for path in _iter_workspace_files(root, "src"):
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        loc = len(text.splitlines())
        if loc > FILE_LOC_LIMIT:
            snapshot.file_loc[rel] = loc
        tree = ast.parse(text, filename=rel)
        func_visitor = _FuncLocVisitor(rel)
        func_visitor.visit(tree)
        snapshot.function_loc.update(func_visitor.over_limit)
        for node in ast.walk(tree):
            _scan_prod_node(rel, node, snapshot, classes)
    snapshot.jsonschema_imports = sorted(set(snapshot.jsonschema_imports))
    snapshot.raw_schema_dicts = sorted(set(snapshot.raw_schema_dicts))
    snapshot.optional_soup_dataclasses = sorted(set(snapshot.optional_soup_dataclasses))
    snapshot.single_impl_protocols = _find_single_impl_protocols(classes)
    snapshot.test_private_imports = _scan_test_private_imports(root)
    snapshot.vulture_prod_unused = _scan_prod_vulture(root)
    return snapshot


def _compare_loc_ceiling(
    *, rule: str, limit: int, current: dict[str, int], baseline: dict[str, int], remediation: str
) -> list[Violation]:
    violations: list[Violation] = []
    for key, loc in sorted(current.items()):
        cap = baseline.get(key)
        if cap is None:
            violations.append(Violation(rule, key, f"{loc} LOC exceeds ceiling {limit}", remediation))
        elif loc > cap:
            violations.append(
                Violation(rule, key, f"{loc} LOC grew above legacy baseline cap {cap} (target <= {limit})", remediation)
            )
    return violations


def _compare_set_ratchet(
    *, rule: str, current: Sequence[str], baseline: Sequence[str], remediation: str
) -> list[Violation]:
    allowed = set(baseline)
    return [
        Violation(rule, entry, "new violation not present in legacy baseline", remediation)
        for entry in sorted(set(current) - allowed)
    ]


def compare_against_baseline(current: ScanSnapshot, baseline: ScanSnapshot) -> list[Violation]:
    """Return every new or worsened architectural violation relative to ``baseline``."""
    violations = _compare_loc_ceiling(
        rule="file-loc", limit=FILE_LOC_LIMIT, current=current.file_loc,
        baseline=baseline.file_loc, remediation=REMEDIATION_FILE_LOC,
    )
    violations.extend(
        _compare_loc_ceiling(
            rule="function-loc", limit=FUNCTION_LOC_LIMIT, current=current.function_loc,
            baseline=baseline.function_loc, remediation=REMEDIATION_FUNC_LOC,
        )
    )
    set_checks: tuple[tuple[str, Sequence[str], Sequence[str], str], ...] = (
        ("jsonschema-import", current.jsonschema_imports, baseline.jsonschema_imports, REMEDIATION_SCHEMA),
        ("raw-schema-dict", current.raw_schema_dicts, baseline.raw_schema_dicts, REMEDIATION_SCHEMA),
        ("optional-soup-dataclass", current.optional_soup_dataclasses, baseline.optional_soup_dataclasses,
         REMEDIATION_OPTIONAL_SOUP),
        ("single-impl-protocol", current.single_impl_protocols, baseline.single_impl_protocols, REMEDIATION_PROTOCOL),
        ("test-private-import", current.test_private_imports, baseline.test_private_imports, REMEDIATION_TEST_PRIVATE),
        ("vulture-prod-unused", current.vulture_prod_unused, baseline.vulture_prod_unused, REMEDIATION_VULTURE_PROD),
    )
    for rule, cur, base, remediation in set_checks:
        violations.extend(_compare_set_ratchet(rule=rule, current=cur, baseline=base, remediation=remediation))
    return violations


def shrink_baseline(current: ScanSnapshot, baseline: ScanSnapshot) -> ScanSnapshot:
    """Return a strictly shrunk baseline; caller must verify zero violations first."""
    return ScanSnapshot(
        file_loc={k: min(v, baseline.file_loc[k]) for k, v in current.file_loc.items() if k in baseline.file_loc},
        function_loc={
            k: min(v, baseline.function_loc[k]) for k, v in current.function_loc.items() if k in baseline.function_loc
        },
        jsonschema_imports=sorted(set(current.jsonschema_imports) & set(baseline.jsonschema_imports)),
        raw_schema_dicts=sorted(set(current.raw_schema_dicts) & set(baseline.raw_schema_dicts)),
        optional_soup_dataclasses=sorted(
            set(current.optional_soup_dataclasses) & set(baseline.optional_soup_dataclasses)
        ),
        single_impl_protocols=sorted(set(current.single_impl_protocols) & set(baseline.single_impl_protocols)),
        test_private_imports=sorted(set(current.test_private_imports) & set(baseline.test_private_imports)),
        vulture_prod_unused=sorted(set(current.vulture_prod_unused) & set(baseline.vulture_prod_unused)),
    )


def _format_violation(violation: Violation) -> str:
    return f"[arch:{violation.rule}] {violation.location}: {violation.detail}\n  remediation: {violation.remediation}"


def _write_baseline(path: Path, snapshot: ScanSnapshot) -> None:
    path.write_text(json.dumps(snapshot.to_json_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _load_baseline(path: Path) -> ScanSnapshot:
    if not path.is_file():
        raise ArchitectureCheckError(f"baseline file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArchitectureCheckError(f"failed to load baseline {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ArchitectureCheckError(f"baseline {path} must contain a JSON object")
    try:
        return ScanSnapshot.from_json_dict(raw)
    except (TypeError, ValueError) as exc:
        raise ArchitectureCheckError(f"failed to load baseline {path}: {exc}") from exc


def _build_parser(default_root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Enforce Daydream architectural anti-slop ratchets.")
    parser.add_argument("--root", type=Path, default=default_root, help="Repository root to scan.")
    parser.add_argument("--baseline", type=Path, default=None, help="Baseline JSON path.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--shrink-baseline", action="store_true",
        help="Shrink/prune removed entries from the baseline; refuses to add or grow any entry.",
    )
    mode.add_argument("--init-baseline", action="store_true", help="Create an initial baseline if absent.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for architecture ratchet verification and baseline shrinking."""
    args = _build_parser(Path(__file__).resolve().parent.parent).parse_args(argv)
    root: Path = args.root.resolve()
    baseline_path: Path = (
        args.baseline.resolve() if args.baseline is not None else root / "scripts" / "architecture_baseline.json"
    )
    if args.init_baseline and baseline_path.exists():
        print(
            f"[arch:error] refusing --init-baseline: {baseline_path} already exists; use --shrink-baseline",
            file=sys.stderr,
        )
        return 2
    try:
        current = scan_repository(root)
        if args.init_baseline:
            _write_baseline(baseline_path, current)
            print(f"Initialized architecture baseline at {baseline_path}")
            return 0
        baseline = _load_baseline(baseline_path)
    except (ArchitectureCheckError, SyntaxError, OSError) as exc:
        print(f"[arch:error] {exc}", file=sys.stderr)
        return 2

    violations = compare_against_baseline(current, baseline)
    if violations:
        for violation in violations:
            print(_format_violation(violation), file=sys.stderr)
        print(f"\nFound {len(violations)} architectural ratchet violation(s).", file=sys.stderr)
        return 1

    if args.shrink_baseline:
        _write_baseline(baseline_path, shrink_baseline(current, baseline))
        print(f"Shrank architecture baseline at {baseline_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
