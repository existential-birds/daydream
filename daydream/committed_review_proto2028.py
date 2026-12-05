"""Throwaway #2028 prototype arm "other files": never merged.

The extra whole-change pass is told which changed files the #2015 ``v0.42.0`` smoke baseline pass did not
open, ranked source before tests, docs and config, then by hunk count. Keyed by ``analyzed_revision.head_sha``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import PurePosixPath
from typing import Any

BASELINE_OPENED_FILES: dict[str, frozenset[str]] = {
    # VeyronSakai_UniCortex_162-e74a1d69
    'e74a1d695f764ce933bb0abac76aceb3b76f6254': frozenset({
        'Editor/Domains/Models/AddMovieRecorderRequest.cs',
        'Editor/Domains/Models/MovieRecorderEncoderType.cs',
        'Editor/Handlers/MovieRecorder/AddMovieRecorderHandler.cs',
        'Editor/Handlers/MovieRecorder/StartMovieRecorderHandler.cs',
        'Editor/Infrastructures/AllRecorderNotSupportedAdapter.cs',
        'Editor/Infrastructures/AllRecorderOperationsAdapter.cs',
        'Editor/Infrastructures/MovieRecordingOperationsAdapter.cs',
        'Editor/Infrastructures/RequestRouter.cs',
        'Editor/UniCortex.Editor.asmdef',
        'Editor/UseCases/AddMovieRecorderUseCase.cs',
        'Samples~/Packages/manifest.json',
        'Tools~/UniCortex.Core.Test/UniCortex.Core.Test.csproj',
        'Tools~/UniCortex.Core.Test/UseCases/MovieRecordingUseCaseTest.cs',
    }),
    # Waferguard_waferguard-ml_17-62d4f66f
    '62d4f66fbeaef3dd84578b7cd547f37d43086a26': frozenset({
        '.gitignore',
        'financial_impact/__init__.py',
        'financial_impact/financial.py',
        'gitignore',
        'wafer_images/waferguard_financial_impact.ipynb',
    }),
    # stuckj_mkvdup_180-4177c9e4
    '4177c9e48dd263a9f2f82299348a77b1aef4abd1': frozenset({
        'DESIGN.md',
        'docs/MATCHING.md',
        'internal/matcher/matcher.go',
        'internal/matcher/matcher_coverage_test.go',
        'internal/matcher/matcher_determinism_test.go',
        'internal/matcher/matcher_entries.go',
        'internal/matcher/matcher_expand.go',
        'internal/matcher/matcher_locality.go',
        'internal/matcher/matcher_parallel.go',
        'internal/matcher/matcher_result.go',
        'internal/matcher/matcher_truehd.go',
        'part:000001',
        'part:000002',
        'part:000006',
        'part:000007',
        'part:000008',
        'part:000009',
        'part:000010',
        'part:000011',
        'part:000012',
        'part:000013',
        'part:000014',
        'part:000018',
        'part:000019',
    }),
    # taskless_skills_16-d7b6f3f5
    'd7b6f3f5d8ce72d2922533e578585a5ce422bc95': frozenset({
        '.changeset/multi-tool-detection.md',
        '.conventions/STYLEGUIDE-CODE.md',
        '.conventions/posthog.md',
        'openspec/changes/archive/2026-04-07-multi-tool-detection/tasks.md',
        'openspec/specs/analytics/spec.md',
        'openspec/specs/cli-init/spec.md',
        'package.json',
        'packages/cli/package.json',
        'packages/cli/src/capabilities.ts',
        'packages/cli/src/commands/help.ts',
        'packages/cli/src/commands/info.ts',
        'packages/cli/src/commands/init.ts',
        'packages/cli/src/help/init.txt',
        'packages/cli/src/index.ts',
        'packages/cli/src/install/frontmatter.ts',
        'packages/cli/src/install/install.ts',
        'packages/cli/src/rules/verify.ts',
        'packages/cli/src/schemas/check.ts',
        'packages/cli/src/telemetry.ts',
        'packages/cli/src/util/format.ts',
        'packages/cli/test/capabilities.test.ts',
        'packages/cli/test/cli.test.ts',
        'packages/cli/test/install.test.ts',
        'packages/cli/tsconfig.json',
        'tsconfig.base.json',
    }),
    # thomHayner_bicycle-repair-stations_6-567f44d4
    '567f44d48ff8667629a470fa0bf808257a24cce2': frozenset({
        '.github/pull_request_template.md',
        'CONTRIBUTING.md',
        'README.md',
        'docs/accessibility.md',
        'index.html',
        'package.json',
        'src/App.tsx',
        'src/components/AdBanner/AdBanner.tsx',
        'src/components/LoadingOverlay.tsx',
        'src/components/Map/SearchLocationMarker.tsx',
        'src/components/Map/StationMarker.tsx',
        'src/components/Map/UserMarker.tsx',
        'src/components/Menu/MenuDrawer.tsx',
        'src/components/Share/ShareSheet.tsx',
        'src/components/Toolbar/Toolbar.tsx',
        'src/context/SettingsContext.tsx',
        'src/context/ShareProvider.tsx',
        'src/index.css',
        'src/lib/leafletConfig.ts',
        'src/pages/AboutPage.tsx',
    }),
}

_TEST_DIRS = frozenset({"test", "tests", "__tests__", "spec", "specs", "testdata", "testing"})
_DOC_SUFFIXES = frozenset({".md", ".rst", ".txt", ".adoc"})
_CONFIG_SUFFIXES = frozenset({".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".lock", ".asmdef", ".csproj",
                              ".sln", ".props", ".xml", ".properties", ".env", ".conf", ".meta"})
_KIND_ORDER = {"source": 0, "test": 1, "docs": 2, "config": 3}


def _file_kind(path: str) -> str:
    """Coarse kind of a changed path: source, test, docs or config."""
    pure = PurePosixPath(path)
    name = pure.name.lower()
    stem = name.split(".")[0]
    directories = [part.lower() for part in pure.parts[:-1]]
    if (any(part in _TEST_DIRS or part.endswith((".test", ".tests")) for part in directories)
            or stem.startswith("test_") or stem.endswith(("_test", "_tests", "_spec"))
            or pure.name.split(".")[0].endswith(("Test", "Tests"))
            or ".test." in name or ".spec." in name):
        return "test"
    if pure.suffix.lower() in _DOC_SUFFIXES or "docs" in directories or "doc" in directories:
        return "docs"
    if pure.suffix.lower() in _CONFIG_SUFFIXES or name.startswith(".") or not pure.suffix:
        return "config"
    return "source"


def files_to_open_first(head_sha: str | None, assignments: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Changed files the baseline pass did not open (all changed files if it opened every one), ranked."""
    opened = BASELINE_OPENED_FILES.get(head_sha or "")
    if opened is None:
        return []
    hunks: dict[str, set[Any]] = {}
    for assignment in assignments:
        hunks.setdefault(assignment["file"], set()).add(assignment.get("hunk_index"))
    unopened = [path for path in hunks if path not in opened] or list(hunks)
    ranked = sorted(unopened, key=lambda path: (_KIND_ORDER[_file_kind(path)], -len(hunks[path]), path))
    return [{"path": path, "kind": _file_kind(path), "hunks": len(hunks[path])} for path in ranked]
