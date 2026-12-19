import json
import os
from collections import Counter
from typing import TYPE_CHECKING

from daydream_improve.detection import detect_stacks

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _write_tree(root: Path, bodies: dict[str, str]) -> None:
    for name, body in bodies.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)


def test_mixed_repository_routes_source_metadata_and_extension_evidence(tmp_path: Path) -> None:
    jsx, mode = "export const App = () => <div/>;", "/** @jsxRuntime automatic */ const App = () => <div/>;"
    sources = {
        "static-import": 'import {useState} from "react";', "require": 'const React = require("react");',
        "jsx-runtime": 'import {jsx} from "react/jsx-runtime";', "jsx-package": jsx, "jsx-config": jsx,
        "pragma": "/** @jsxImportSource react */ const App = () => <div/>;",
        "mode-only": mode, "mode-package": mode, "mode-config": mode, "mode-preact": mode,
        "import-equals": 'import React = require("react");',
        "mixed-import-equals": 'import React from "react"; import Vue = require("vue");',
        "both-import-equals": 'import React = require("react"); import Vue = require("vue");',
        "angular": 'import {Component} from "@angular/core";', "vue": 'import {ref} from "vue";',
        "svelte": 'import {onMount} from "svelte";',
        "preact": "/** @jsxImportSource preact */ const App = () => <div/>;",
        "mixed-import": 'import React from "react"; import {ref} from "vue";',
        "mixed-package": jsx, "config-wins": jsx, "non-jsx": "export const twice = (n: number) => n * 2;",
        "decoy": '// import React from "react";\nconst text = `import React from "react"`;', "jsx-alone": jsx}
    metadata: dict[str, object] = {f"cases/{name}/package.json": {} for name in sources}
    for name in ("jsx-package", "mode-package", "non-jsx", "config-wins"):
        metadata[f"cases/{name}/package.json"] = {"dependencies": {"react": "*"}}
    metadata["cases/mixed-package/package.json"] = {"dependencies": {"react": "*", "vue": "*"}}
    for name in ("jsx-config", "mode-config"):
        metadata[f"cases/{name}/tsconfig.json"] = {"compilerOptions": {"jsx": "react-jsx"}}
    for name in ("mode-preact", "config-wins"):
        metadata[f"cases/{name}/tsconfig.json"] = {"compilerOptions": {"jsxImportSource": "preact"}}
    bodies = {f"cases/{name}/App.tsx": source for name, source in sources.items()}
    bodies.update({name: json.dumps(value) for name, value in metadata.items()})
    bodies.update({
        "backend/api/main.py": "VALUE = 1\n", "backend/api/queries.sql": "SELECT 1;\n", "pyproject.toml": "[project]\n",
        "migrations/001.sql": "SELECT 1;\n", "src/lib.rs": "pub fn run() {}\n", "README.md": "# Changed docs\n",
        "config.yaml": "enabled: true\n", "Dockerfile": "FROM scratch\n", "shared.sql": "SELECT 1;\n",
        "scripts/custom.cjs": "// Build script\n", "unowned/App.tsx": jsx})
    _write_tree(tmp_path, bodies)
    assert [(s.stack_name, s.files) for s in detect_stacks(["config.yaml", "pyproject.toml"], target_dir=tmp_path)] == [
        ("generic", ["config.yaml", "pyproject.toml"])]
    initial = detect_stacks(["pyproject.toml", "backend/api/main.py", "migrations/001.sql"], target_dir=tmp_path)
    assert [(s.stack_name, s.files) for s in initial] == [
        ("python", ["backend/api/main.py", "migrations/001.sql", "pyproject.toml"])]
    result = detect_stacks(list(reversed(bodies)), target_dir=tmp_path)
    react_names = {"static-import", "require", "jsx-runtime", "jsx-package", "jsx-config", "pragma",
                   "mode-package", "mode-config", "import-equals"}
    react = {f"cases/{name}/App.tsx" for name in react_names} | {
        "cases/jsx-package/package.json", "cases/mode-package/package.json", "cases/non-jsx/package.json",
        "cases/config-wins/package.json", "cases/jsx-config/tsconfig.json", "cases/mode-config/tsconfig.json"}
    python = {"backend/api/main.py", "backend/api/queries.sql", "pyproject.toml"}
    expected = {"python": sorted(python), "react": sorted(react), "rust": ["src/lib.rs"],
                "generic": sorted(set(bodies) - react - python - {"src/lib.rs"})}
    assert all(({s.stack_name: s.files for s in result} == expected, not any(s.is_docs_only for s in result)))
    assert Counter(path for s in result for path in s.files) == Counter(bodies.keys())


def test_unavailable_package_evidence_cannot_borrow_a_valid_siblings_framework(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    packages = ("deleted", "malformed", "invalid-workspace-date", "cycle", "external-extends", "unreadable",
                "metadata-symlink", "escape")
    jsx = "export const App = () => <div/>;"
    bodies = {f"{p}/App.tsx": jsx for p in packages if p != "deleted"}
    bodies.update({f"{p}/package.json": '{"dependencies":{"react":"*"}}' for p in packages})
    bodies.update({
        "react.ts": 'import React from "react";', "malformed/package.json": "{broken",
        "invalid-workspace-date/pnpm-workspace.yaml": 'packages: ["apps/*"]\ninvalid: 2026-99-99\n',
        "cycle/tsconfig.json": '{"extends":"./base.json"}', "cycle/base.json": '{"extends":"./tsconfig.json"}',
        "external-extends/tsconfig.json": '{"extends":"framework-config"}'})
    _write_tree(tmp_path, bodies)
    outside_source, outside_metadata = (
        tmp_path.parent / f"{tmp_path.name}{name}" for name in ("-outside.tsx", "-package.json"))
    outside_source.write_text('import React from "react";')
    outside_metadata.write_text('{"dependencies":{"react":"*"}}')
    escaped, metadata_link = tmp_path / "escape/App.tsx", tmp_path / "metadata-symlink/package.json"
    for link, target in ((escaped, outside_source), (metadata_link, outside_metadata)):
        link.unlink()
        link.symlink_to(target)
    original_open, opened = os.open, []
    def inspect_open(candidate: Path, flags: int) -> int:
        opened.append(candidate)
        if candidate == tmp_path / "unreadable/package.json":
            raise PermissionError("package unavailable")
        return original_open(candidate, flags)
    monkeypatch.setattr("daydream_improve.framework_detection.os.open", inspect_open)
    changed = ["react.ts", *(f"{p}/App.tsx" for p in packages), f"../{outside_source.name}"]
    assert {s.stack_name: s.files for s in detect_stacks(changed, target_dir=tmp_path)} == {
        "react": ["react.ts"], "generic": sorted(changed[1:])}
    assert tmp_path / "unreadable/package.json" in opened
    assert not {escaped, metadata_link, outside_source, outside_metadata}.intersection(opened)


def test_workspace_inventory_keeps_each_unowned_child_generic(tmp_path: Path) -> None:
    patterns = ["apps/web", "apps/*", "apps/**", "apps/w?b", "apps/[wm]*", "apps/{web,mobile}", "apps/@(web|mobile)",
                r"apps\*"]
    changed = []
    for kind in ("package.json", "pnpm-workspace.yaml"):
        for index, pattern in enumerate(patterns):
            root = tmp_path / f"{kind}-{index}"
            (root / "apps/web").mkdir(parents=True)
            package: dict[str, object] = {"dependencies": {"react": "*"}}
            if kind == "package.json":
                package["workspaces"] = [pattern]
            else:
                (root / kind).write_text("packages: " + json.dumps([pattern]) + "\n")
            (root / "package.json").write_text(json.dumps(package))
            (root / "apps/web/App.tsx").write_text("const App = () => <div/>;")
            changed.append(f"{root.name}/apps/web/App.tsx")
    healthy = tmp_path / "healthy"
    healthy.mkdir()
    (healthy / "package.json").write_text('{"dependencies":{"react":"*"}}')
    (healthy / "App.tsx").write_text("const App = () => <div/>;")
    result = detect_stacks([*reversed(changed), "healthy/App.tsx"], target_dir=tmp_path)
    assert {s.stack_name: s.files for s in result} == {"react": ["healthy/App.tsx"], "generic": sorted(changed)}
    root = tmp_path / "frontend-only"
    frontend = ["frontend/app/components/__tests__/Modal.test.tsx", "frontend/app/shelf/Input.tsx", "frontend/App.tsx"]
    react_files = [*frontend, "package.json", "tsconfig.json", "frontend/fixtures/data.json", "frontend/Makefile"]
    infrastructure = [".github/workflows/daydream.yml", "Makefile", "docs/README.md", "quality.json",
                      "scripts/check.cjs", "scripts/ci/check.mjs", "frontend/helpers.mjs"]
    for path in frontend:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text('import React from "react"; export const View = () => <div/>;')
    (root / "package.json").write_text('{"dependencies":{"react":"*"}}')
    (root / "tsconfig.json").write_text('{"compilerOptions":{"jsx":"react-jsx"}}')
    stacks = {s.stack_name: s.files for s in detect_stacks(react_files + infrastructure, target_dir=root)}
    assert (set(stacks["react"]), set(stacks["generic"])) == (set(react_files), set(infrastructure))


def test_local_packages_route_their_own_configs(tmp_path: Path) -> None:
    bodies = {
        "package.json": {"workspaces": ["packages/*"], "dependencies": {"react": "*"}},
        "tsconfig.json": {"compilerOptions": {"jsx": "react-jsx"}},
        "packages/react/package.json": {"dependencies": {"react": "*"}},
        "packages/vue/package.json": {"dependencies": {"vue": "*"}},
        "packages/node/package.json": {}, "packages/web/package.json": {},
        "packages/web/tsconfig.json": {"extends": "../../tsconfig.json"},
        "packages/react/tsconfig.json": {"compilerOptions": {"jsx": "react-jsx"}},
        "packages/vue/tsconfig.json": {"compilerOptions": {"jsxImportSource": "vue"}}}
    files = list(bodies)
    _write_tree(tmp_path, {path: json.dumps(body) for path, body in bodies.items()})
    for package_name in ("react", "vue", "node", "web"):
        path = f"packages/{package_name}/App.tsx"
        (tmp_path / path).write_text("export const App = () => <div/>;")
        files.append(path)
    scopes = {s.stack_name: s.files for s in detect_stacks(files, target_dir=tmp_path)}
    assert scopes["react"] == [
        "package.json", "packages/react/App.tsx", "packages/react/package.json", "packages/react/tsconfig.json",
        "packages/web/App.tsx", "packages/web/tsconfig.json", "tsconfig.json"]
    assert scopes["generic"] == sorted(set(files) - set(scopes["react"]))
    assert Counter(f for paths in scopes.values() for f in paths) == Counter(files)


def _budget_files(root: Path, limit: str) -> list[str]:
    if limit == "metadata-count":
        for index in range(129):
            directory = root / f"pkg{index:03}"
            directory.mkdir()
            (directory / "package.json").write_text('{"dependencies":{"react":"*"}}')
            (directory / "App.tsx").write_text("const App = () => <div/>;")
        return [f"pkg{index:03}/App.tsx" for index in range(129)]
    files = []
    for index in range(257 if limit == "source-count" else 2):
        path = f"source{index:03}.ts"
        text = 'import React from "react";\n'
        if limit == "source-bytes":
            text += "//" + " " * (256 * 1024 + index - len(text) - 2)
        (root / path).write_text(text)
        files.append(path)
    return files


def test_framework_inspection_budget_boundaries(tmp_path: Path) -> None:
    for limit in ("source-count", "source-bytes", "metadata-count"):
        root = tmp_path / limit
        root.mkdir()
        files = _budget_files(root, limit)
        scopes = {s.stack_name: s.files for s in detect_stacks(list(reversed(files)), target_dir=root)}
        assert (scopes["react"], scopes["generic"]) == (files[:-1], files[-1:])
        assert Counter(f for paths in scopes.values() for f in paths) == Counter(files)
