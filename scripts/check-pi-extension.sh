#!/usr/bin/env bash
# Prove daydream/backends/pi_extension.ts against the exact pinned Node and Pi runtime (#2233, #2232).
# Pass --install to sync tests/pi_extension/node_modules from package-lock.json; default mode is offline.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

INSTALL=0
if [[ "${1:-}" == "--install" ]]; then
  INSTALL=1
fi

PYTHON="python3"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  if [[ -x ".venv/bin/python" ]]; then
    PYTHON=".venv/bin/python"
  else
    echo "check-pi-extension: python3 (or .venv/bin/python) is required" >&2
    exit 1
  fi
fi

EXPECTED_NODE="$("$PYTHON" - <<'PY'
import json
from pathlib import Path
pkg = json.loads(Path("tests/pi_extension/package.json").read_text(encoding="utf-8"))
print(pkg["engines"]["node"])
PY
)"
EXPECTED_PI="$("$PYTHON" - <<'PY'
import re
from pathlib import Path
text = Path("daydream/host_tool_state.py").read_text(encoding="utf-8")
match = re.search(r'^PI_VERSION\s*=\s*"([^"]+)"', text, re.MULTILINE)
assert match, "PI_VERSION not found in daydream/host_tool_state.py"
print(match.group(1))
PY
)"

"$PYTHON" - "$EXPECTED_NODE" "$EXPECTED_PI" <<'PY'
import json, re, sys
from pathlib import Path
exp_node, exp_pi = sys.argv[1], sys.argv[2]
pkg = json.loads(Path("tests/pi_extension/package.json").read_text(encoding="utf-8"))
dep = pkg["devDependencies"]["@earendil-works/pi-coding-agent"]
if dep != exp_pi:
    raise SystemExit(f"tests/pi_extension/package.json pins Pi {dep}, expected PI_VERSION={exp_pi}")
ext = Path("daydream/backends/pi_extension.ts").read_text(encoding="utf-8")
node_match = re.search(r'process\.versions\.node\s*!==\s*"([^"]+)"', ext)
if not node_match or node_match.group(1) != exp_node:
    raise SystemExit(f"pi_extension.ts Node check does not match engines.node={exp_node}")
pi_py = Path("daydream/backends/pi.py").read_text(encoding="utf-8")
if f'("node", "v{exp_node}")' not in pi_py:
    raise SystemExit(f"daydream/backends/pi.py Node check does not match engines.node={exp_node}")
PY

NODE_BIN=""
NPM_BIN=""
if command -v node >/dev/null 2>&1 && [[ "$(node -v)" == "v${EXPECTED_NODE}" ]]; then
  NODE_BIN="$(command -v node)"
  NPM_BIN="$(command -v npm || true)"
elif command -v mise >/dev/null 2>&1; then
  if CANDIDATE="$(mise which node --tool "node@${EXPECTED_NODE}" 2>/dev/null || true)"; then
    if [[ -n "$CANDIDATE" && "$("$CANDIDATE" -v)" == "v${EXPECTED_NODE}" ]]; then
      NODE_BIN="$CANDIDATE"
      NPM_BIN="$(dirname "$CANDIDATE")/npm"
    fi
  fi
fi
if [[ -z "$NODE_BIN" ]]; then
  echo "check-pi-extension: Node v${EXPECTED_NODE} is required (install via CI setup-node or: mise install node@${EXPECTED_NODE})" >&2
  exit 1
fi

LOCK_FILE="tests/pi_extension/package-lock.json"
MANIFEST_FILE="tests/pi_extension/package.json"
MARKER_FILE="tests/pi_extension/node_modules/.daydream-lock-sha256"
LOCK_SHA="$("$PYTHON" - "$MANIFEST_FILE" "$LOCK_FILE" <<'PY'
import hashlib, sys
from pathlib import Path
digest = hashlib.sha256()
for arg in sys.argv[1:]:
    digest.update(Path(arg).read_bytes())
    digest.update(b"\0")
print(digest.hexdigest())
PY
)"
INSTALLED_PI="$("$PYTHON" - <<'PY'
import json
from pathlib import Path
p = Path("tests/pi_extension/node_modules/@earendil-works/pi-coding-agent/package.json")
print(json.loads(p.read_text(encoding="utf-8"))["version"] if p.is_file() else "")
PY
)"
INSTALLED_SHA="$(cat "$MARKER_FILE" 2>/dev/null || true)"

IN_SYNC=0
if [[ "$INSTALLED_PI" == "$EXPECTED_PI" && "$INSTALLED_SHA" == "$LOCK_SHA" ]]; then
  IN_SYNC=1
fi

if [[ "$INSTALL" -eq 1 ]]; then
  if [[ "$IN_SYNC" -eq 0 ]]; then
    if [[ -z "$NPM_BIN" || ! -x "$NPM_BIN" ]]; then
      echo "check-pi-extension: npm was not found beside ${NODE_BIN}" >&2
      exit 1
    fi
    PATH="$(dirname "$NODE_BIN"):$PATH" "$NPM_BIN" --prefix tests/pi_extension ci --ignore-scripts --include=dev
    printf '%s\n' "$LOCK_SHA" > "$MARKER_FILE"
  fi
  exit 0
fi

if [[ "$IN_SYNC" -eq 0 ]]; then
  echo "check-pi-extension: tests/pi_extension/node_modules is missing or stale; run make install" >&2
  exit 1
fi

exec "$NODE_BIN" --test tests/pi_extension/test_pi_extension.ts
