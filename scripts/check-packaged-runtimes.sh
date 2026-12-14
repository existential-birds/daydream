#!/usr/bin/env bash
# Build and verify core (wheel + sdist + wheel-from-sdist + twine metadata) and the lockstep
# daydream-atif wheel, then install both with locked dependencies in a clean venv.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
work_dir="$(mktemp -d)"
trap 'rm -rf "$work_dir"' EXIT

uv build --wheel --out-dir "$work_dir/direct" "$repo_root"
direct_wheel=("$work_dir"/direct/*.whl)
uv build --sdist --out-dir "$work_dir/dist" "$repo_root"
sdist=("$work_dir"/dist/*.tar.gz)
uv build --wheel --out-dir "$work_dir/dist" "${sdist[0]}"
wheel=("$work_dir"/dist/*.whl)
uv build --wheel --package daydream-atif --out-dir "$work_dir/atif" "$repo_root"
atif_wheel=("$work_dir"/atif/*.whl)

uv run --no-sync twine check --strict "${work_dir}"/dist/*

python="$(uv python find 3.14)"
"$python" - "${direct_wheel[0]}" "${wheel[0]}" "$repo_root" <<'PY'
import sys
from pathlib import Path
from zipfile import ZipFile

with ZipFile(sys.argv[1]) as direct, ZipFile(sys.argv[2]) as from_sdist:
    direct_files, sdist_files = sorted(direct.namelist()), sorted(from_sdist.namelist())
    if direct_files != sdist_files:
        only_direct = sorted(set(direct_files) - set(sdist_files))
        only_sdist = sorted(set(sdist_files) - set(direct_files))
        sys.exit(f'wheel built from sdist differs from direct wheel: only_direct={only_direct} only_sdist={only_sdist}')
    shipped = set(sdist_files)
    source = Path(sys.argv[3])
    resources = {path.relative_to(source).as_posix() for pattern in (
        'daydream/templates/workflows/**/*.yml', 'daydream/backends/pi_*.ts',
    ) for path in source.glob(pattern) if path.is_file() and '__pycache__' not in path.parts and not path.name.startswith('.')}
    if missing := sorted(resources - shipped):
        sys.exit(f'wheel is missing packaged resources: {missing}')
PY

uv export --project "$repo_root" --frozen --no-dev --no-emit-project --format requirements-txt \
    --output-file "$work_dir/runtime.lock" > /dev/null
cd "$work_dir"
uv venv --python "$python" runtime
uv pip install --python runtime/bin/python --require-hashes -r runtime.lock
uv pip install --python runtime/bin/python --no-deps "${wheel[0]}" "${atif_wheel[0]}"
uv pip check --python runtime/bin/python
runtime/bin/python -I -c 'from daydream.cli import main'
# daydream-atif is released in lockstep: its version is core's, and `uv pip check` proved its core pin.
runtime/bin/python -I - <<'PY'
import sys
from importlib.metadata import version

core, atif = version('daydream-review'), version('daydream-atif')
if atif != core:
    sys.exit(f'daydream-atif {atif} is not released with daydream-review {core}')
PY
runtime/bin/daydream --help > /dev/null
runtime/bin/daydream review --help > /dev/null
runtime/bin/daydream setup --help > /dev/null
runtime/bin/daydream-atif export --help > /dev/null
