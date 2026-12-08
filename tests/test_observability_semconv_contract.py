"""Pin upstream GenAI fixture provenance and bytes independently of runtime span behavior."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SEMCONV_COMMIT = "94f432d7126f5884d30a2cdde6f4e89908ebb6fd"
RAW_URL = "https://raw.githubusercontent.com/open-telemetry/semantic-conventions-genai/"


def test_manifest_pins_expected_commit_and_files() -> None:
    manifest = json.loads((FIXTURES / "observability_contract" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source"] == {**manifest["source"], "commit": SEMCONV_COMMIT, "type": "git_commit",
                                  "repo": "open-telemetry/semantic-conventions-genai"}
    files = manifest["files"]
    assert {"registry.yaml", "spans.yaml", "gen-ai-input-messages.json", "gen-ai-output-messages.json",
            "gen-ai-system-instructions.json", "gen-ai-tool-definitions.json"} <= set(files)
    for name, entry in files.items():
        raw = (FIXTURES / "observability_semconv" / name).read_bytes()
        assert (entry["bytes"], entry["sha256"]) == (len(raw), hashlib.sha256(raw).hexdigest()), name
        assert entry["url"].startswith(RAW_URL), name
        assert SEMCONV_COMMIT in entry["url"], name
