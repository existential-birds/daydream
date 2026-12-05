"""Throwaway #2028 prototype arm "dig": never merged.

The extra whole-change pass is told the files where the #2015 ``v0.42.0`` smoke baseline run has findings, those
findings as already reported, and to find what else is wrong there. Keyed by ``analyzed_revision.head_sha``.
"""

from __future__ import annotations

from typing import Any

BASELINE_FINDINGS: dict[str, tuple[dict[str, str | int], ...]] = {
    # VeyronSakai_UniCortex_162-e74a1d69
    'e74a1d695f764ce933bb0abac76aceb3b76f6254': (
        {
            'file': 'Editor/Handlers/MovieRecorder/AddMovieRecorderHandler.cs',
            'line': 37,
            'severity': 'low',
            'title': 'AddMovieRecorderHandler leaves JSON parse failures and null deserialized requests uncaught',
            'claim': (
                'AddMovieRecorderHandler only catches InvalidOperationException and NotSupportedException, but '
                'JsonUtility.FromJson<AddMovieRecorderRequest>(body) throws ArgumentException for malformed JSON and '
                'returns null for the liter'
            ),
        },
        {
            'file': 'Editor/Infrastructures/AllRecorderNotSupportedAdapter.cs',
            'line': 10,
            'severity': 'low',
            'title': 'New AllRecorder adapter scripts ship without .meta files',
            'claim': (
                'The new scripts Editor/Infrastructures/AllRecorderOperationsAdapter.cs and '
                'AllRecorderNotSupportedAdapter.cs have no accompanying .cs.meta files, unlike every other script in '
                'that directory (including the sibling MovieRe'
            ),
        },
        {
            'file': 'Editor/UniCortex.Editor.asmdef',
            'line': 26,
            'severity': 'medium',
            'title': 'Recorder versionDefine allows package versions older than the APIs used',
            'claim': (
                'UniCortex.Editor.asmdef defines UNICORTEX_RECORDER for com.unity.recorder >= 2.0.0, but the code '
                'that define guards uses the UnityEditor.Recorder.Encoder API (CoreEncoderSettings with '
                'OutputCodec/VideoEncodingQuality, Pr'
            ),
        },
        {
            'file': 'Editor/UseCases/AddMovieRecorderUseCase.cs',
            'line': 20,
            'severity': 'low',
            'title': 'Use case default arguments never take effect because the handler always passes explicit strings',
            'claim': (
                'AddMovieRecorderUseCase.ExecuteAsync and IMovieRecordingOperations.AddMovieRecorder declare default '
                'encoder/encodingQuality values, but AddMovieRecorderHandler always passes request.encoder ?? '
                'string.Empty and request.en'
            ),
        },
        {
            'file': 'Editor/Infrastructures/AllRecorderOperationsAdapter.cs',
            'line': 67,
            'severity': 'medium',
            'title': 'Recorder error reflection failure aborts the whole recorder listing',
            'claim': (
                'RecorderErrorHelper.GetErrors throws when the RecorderSettings.GetErrors reflection lookup or '
                'invocation fails, and AllRecorderOperationsAdapter.GetRecorderList calls it for every recorder '
                'without isolation, so a single '
            ),
        },
        {
            'file': 'Tools~/UniCortex.Core.Test/UseCases/MovieRecordingUseCaseTest.cs',
            'line': 96,
            'severity': 'low',
            'title': (
                'Recording cleanup searches the Unity project directory while the test writes recordings to the temp '
                'directory'
            ),
            'claim': (
                'StartAndStop_InPlayMode_ReturnsOutputPath records to Path.GetTempPath(), but its finally-block '
                'cleanup DeleteRecordingFiles only deletes UniCortex_Test_*.mp4 files under UNICORTEX_PROJECT_PATH.'
            ),
        },
    ),
    # Waferguard_waferguard-ml_17-62d4f66f
    '62d4f66fbeaef3dd84578b7cd547f37d43086a26': (
        {
            'file': 'wafer_images/waferguard_financial_impact.ipynb',
            'line': 257,
            'severity': 'high',
            'title': 'Notebook calls wg_fin.run_inference/load_artifacts that the extracted library does not define',
            'claim': (
                'The pipeline cell calls wg_fin.load_artifacts() and wg_fin.run_inference(), but the new library '
                'financial_impact/financial.py defines neither function (it only ships merge_predictions, '
                'decode_labels, build_batch_df, deco'
            ),
        },
        {
            'file': 'financial_impact/financial.py',
            'line': 235,
            'severity': 'medium',
            'title': 'financial_params argument of compute_financials is ignored',
            'claim': (
                'compute_financials accepts a financial_params override but never uses it: the only parameter lookup '
                'is get_params(binary_label), which reads the module-global FINANCIAL_PARAMS, so the local '
                'financial_params assignment is'
            ),
        },
        {
            'file': 'wafer_images/waferguard_financial_impact.ipynb',
            'line': 169,
            'severity': 'medium',
            'title': 'Import precedes sys.path setup and repo_root is a machine-specific absolute path',
            'claim': (
                'The cell imports financial_impact before adding repo_root to sys.path, and repo_root is a hardcoded '
                "absolute path from the author's machine (/Users/hernanmontoyag/Desktop/Capstone/waferguard-ml)."
            ),
        },
        {
            'file': '.gitignore',
            'line': 89,
            'severity': 'low',
            'title': 'Unrelated removal of PDF ignore rules',
            'claim': (
                "The .gitignore change replaces the existing 'PresentationPDFs/' and 'architecture_report.pdf' "
                "ignore rules with 'requirements.txt' and a single generated-report path, dropping ignores for "
                'binary artifacts this change nev'
            ),
        },
        {
            'file': '.gitignore',
            'line': 90,
            'severity': 'low',
            'title': 'Generated-report ignore rule hardcoded to one batch',
            'claim': (
                'The new ignore entry pins exactly one generated file, '
                'reports_LOT_001/refactor_demo/batch_summary_LOT_001.json, rather than the generated report '
                'directory.'
            ),
        },
        {
            'file': 'financial_impact/financial.py',
            'line': 233,
            'severity': 'low',
            'title': 'Docstring omits config keys the summary depends on',
            'claim': (
                "compute_financials' docstring lists only WPH, VALUE_PER_WAFER, REPAIR_HOURS, PLANNING_HORIZON, "
                'BATCH_ID and CONFIDENCE_THRESHOLD as required config keys, but the body also reads the lowercase '
                "keys 'total_wafers' and 'low"
            ),
        },
        {
            'file': 'financial_impact/financial.py',
            'line': 273,
            'severity': 'low',
            'title': 'Empty batch crashes on sort_values before the empty guards',
            'claim': (
                "compute_financials sorts on 'priority_score' immediately after constructing the DataFrame, before "
                'the empty-frame guards used later in the same function.'
            ),
        },
    ),
    # stuckj_mkvdup_180-4177c9e4
    '4177c9e48dd263a9f2f82299348a77b1aef4abd1': (
        {
            'file': 'internal/matcher/matcher_parallel.go',
            'line': 767,
            'severity': 'low',
            'title': 'Global coverage bitmap is now write-only after removing its readers',
            'claim': (
                'The global coverage bitmap (m.coveredChunks) is now write-only: this change deletes the production '
                'readers isChunkCoveredParallel and isRangeCoveredParallel, and no production code reads '
                'm.coveredChunks afterwards. markC'
            ),
        },
        {
            'file': 'internal/matcher/matcher_parallel.go',
            'line': 218,
            'severity': 'low',
            'title': "Global coverage bitmap is now write-only; 'for TrueHD gap-fill' comment is wrong",
            'claim': (
                "The new comment at matchPacketBatch says coverage writes go to the global bitmap 'for TrueHD "
                "gap-fill', but fillTrueHDGaps only calls markChunksCovered and never reads m.coveredChunks. The "
                'parenthetical is wrong: no gap-'
            ),
        },
        {
            'file': 'internal/matcher/matcher_parallel.go',
            'line': 126,
            'severity': 'low',
            'title': 'MatchedPackets undercounts packets covered by inter-batch expansion',
            'claim': (
                'MatchedPackets can undercount packets whose bytes are covered by an expansion from another batch. '
                "matchParallel counts only packetMatched[], while matchPacketBatch sets 'matched' from batch-local "
                'coverage; a verified reg'
            ),
        },
        {
            'file': 'internal/matcher/matcher_parallel.go',
            'line': 462,
            'severity': 'low',
            'title': 'syncBatchEdges recovery bypasses NAL-level diagnostic bookkeeping',
            'claim': (
                'When syncBatchEdges recovers an unmatched head NAL via tryLocalityMatch, it appends the region and '
                'sets packetMatched but does not run the NAL diagnostic bookkeeping that recordMatch performs: '
                'diagVideoNALsMatched, diagV'
            ),
        },
        {
            'file': 'internal/matcher/matcher_parallel.go',
            'line': 466,
            'severity': 'low',
            'title': 'Head-derived hint stored as batch tail locality makes a stale prediction look valid',
            'claim': (
                "batchEdgeInfo.tailLocality is documented as the locality after the batch's last packet, but "
                'syncBatchEdges overwrites it with locality taken from the just-recovered head region when the batch '
                'had no matches. On the next '
            ),
        },
        {
            'file': 'internal/matcher/matcher_coverage_test.go',
            'line': 11,
            'severity': 'low',
            'title': 'Coverage tests now validate a bitmap that production only writes',
            'claim': (
                "matcher_coverage_test.go's TestCoverageBitmap tests only exercise the global markChunksCovered "
                'writer through the test-only isRangeCoveredGlobal helper. Production matching now reads '
                'localCoverage, so these tests validat'
            ),
        },
        {
            'file': 'internal/matcher/matcher_determinism_test.go',
            'line': 155,
            'severity': 'medium',
            'title': 'Determinism test never reaches the inter-batch edge-sync path it is meant to guard',
            'claim': (
                'TestMatchDeterminism never exercises the new deterministic inter-batch edge-sync path: '
                'generateDeterminismTestData sets idx.UsesESOffsets = false, and syncBatchEdges returns early when '
                '!UsesESOffsets; tryLocalityMatch al'
            ),
        },
        {
            'file': 'internal/matcher/matcher_determinism_test.go',
            'line': 246,
            'severity': 'low',
            'title': 'Fatal entry-count mismatch leaks the delta temp file and MKV mmap',
            'claim': (
                'In TestMatchDeterminism, the fatal entry-count mismatch branch calls t.Fatalf without '
                'result.Close() or m.Close(). Match always mmaps the MKV and buildEntries always creates a delta '
                'temp file, so this fatal path leaks bo'
            ),
        },
    ),
    # taskless_skills_16-d7b6f3f5
    'd7b6f3f5d8ce72d2922533e578585a5ce422bc95': (
        {
            'file': 'openspec/changes/archive/2026-04-07-multi-tool-detection/tasks.md',
            'line': 47,
            'severity': 'low',
            'title': 'Task 4.3 claims OpenCode and .agents checkStaleness tests that do not exist',
            'claim': (
                "Task 4.3 in the archived multi-tool-detection change is checked off as 'Test checkStaleness returns "
                "correct status for each newly supported tool (OpenCode, Cursor, `.agents/`)', but "
                'packages/cli/test/install.test.ts cont'
            ),
        },
    ),
    # thomHayner_bicycle-repair-stations_6-567f44d4
    '567f44d48ff8667629a470fa0bf808257a24cce2': (
        {
            'file': 'src/components/Menu/MenuDrawer.tsx',
            'line': 86,
            'severity': 'medium',
            'title': 'Unstable onClose dependency makes MenuDrawer re-run its focus trap on every parent render',
            'claim': (
                'The new MenuDrawer focus-management effect lists `onClose` in its dependency array, but its only '
                "caller passes an inline arrow (`onClose={() => setMenuOpen(false)}`), so the effect's cleanup and "
                'body re-run on every Tool'
            ),
        },
        {
            'file': 'src/components/Menu/MenuDrawer.tsx',
            'line': 110,
            'severity': 'medium',
            'title': 'MenuDrawer is marked aria-modal even while closed and permanently mounted',
            'claim': (
                'The drawer panel is always rendered (open only toggles the `-translate-x-full` transform) and now '
                'unconditionally carries `role="dialog"` and `aria-modal="true"`; nothing sets `aria-hidden`, '
                '`inert`, or conditional rende'
            ),
        },
        {
            'file': 'src/components/Map/StationMarker.tsx',
            'line': 89,
            'severity': 'low',
            'title': 'Marker alt props are inert on divIcons and names still come from title tooltips',
            'claim': (
                'The added `title`/`alt` props on the map Markers do not supply the claimed accessible names: every '
                'marker icon is an `L.divIcon`, and Leaflet only applies the `alt` option to `<img>` icons, so the '
                '`alt` attributes never '
            ),
        },
        {
            'file': 'CONTRIBUTING.md',
            'line': 66,
            'severity': 'low',
            'title': 'Axe check instructions omit starting a server on port 4173',
            'claim': (
                'The new accessibility regression instructions run `npx @axe-core/cli` against http://127.0.0.1:4173 '
                'immediately after `npm run build`, but no step starts a server on that port (`npm run preview`), so '
                'the documented comma'
            ),
        },
    ),
}


def baseline_dig(head_sha: str | None) -> dict[str, Any] | None:
    """The baseline run's finding files and its findings as already reported, or None for another revision."""
    findings = BASELINE_FINDINGS.get(head_sha or "")
    if findings is None:
        return None
    return {"files": sorted({str(finding["file"]) for finding in findings}), "already_reported": list(findings)}
