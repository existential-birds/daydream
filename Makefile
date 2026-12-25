.PHONY: install lint typecheck test test-scripts actionlint check static lockcheck package-check hooks deadcode coverage-report check-naming complexity import-lint arch-lint pi-extension-test

# Use all logical CPUs, including hyperthreads.
PYTEST_WORKERS ?= logical

install:
	# All extras so `make check` runs every test with the dependencies it exercises.
	uv sync --all-extras
	bash scripts/check-pi-extension.sh --install

package-check:
	bash scripts/check-packaged-runtimes.sh

lint:
	uv run ruff check daydream tests packages scripts/check_architecture.py scripts/measure_finalization_memory.py scripts/release.py

typecheck:
	uv run mypy daydream tests packages scripts/check_architecture.py scripts/measure_finalization_memory.py scripts/release.py

# Whole-project dead-code detection (#935), configured in [tool.vulture].
deadcode:
	uv run vulture daydream tests packages

# Cognitive complexity cap (#2057, #2070), configured in [tool.complexipy] with no snapshot allowlist.
complexity:
	uv run complexipy

# Architectural package-boundary and acyclic-siblings contracts (#2057), configured in [tool.importlinter].
import-lint:
	uv run lint-imports

# AST anti-slop rules and prod-only vulture gate (#2057, #2070); scripts/architecture_baseline.json stays empty.
arch-lint:
	uv run python scripts/check_architecture.py

# Keep the coverage floor on the complete suite so focused pytest runs stay plain.
# Write coverage.xml even on failure for the PR's diagnostic artifact.
test:
	uv run pytest -n $(PYTEST_WORKERS) --cov --cov-branch --cov-report=term-missing --cov-report=xml

# Only the trace scripts live outside pytest's testpaths. The full suite includes tests/test_release.py.
test-scripts:
	uv run python -m unittest discover -s .agents/skills/daydream-trace-analysis/scripts -p 'test_*.py'

# Machine-readable coverage report for humans who want the XML locally; the
# terminal term-missing report + coverage floor enforcement already happen inside
# `test` via its coverage flags (#932). docs/coverage.md documents the full flow.
coverage-report:
	@test -f coverage.xml || { echo "no coverage.xml — run make test first"; exit 1; }
	@echo "coverage.xml present (uploaded as a CI artifact on the check job)."

# actionlint over every workflow the project ships (repo-owned plus all
# template files, nested included), pinned through the uv dev group.
actionlint:
	uv run actionlint -color .github/workflows/*.yml daydream/templates/workflows/*.yml daydream/templates/workflows/single/*.yml

# Fail if uv.lock has drifted from pyproject.toml (e.g. a release bumped the
# version but forgot `uv lock`). Read-only: `--check` never heals the lock, and
# this must run BEFORE any `uv run`/`uv sync` step, which would silently re-lock.
lockcheck:
	uv lock --check

# Run all CI checks locally: lockcheck and the root uv sync --all-extras install
# step first (both before any uv run heals the lock), matching ci.yml's check job.
check: lockcheck install static test coverage-report

# Independent static checks run in parallel, so the gate pays for the slowest
# one rather than their sum. Run `make check` itself without -j so pytest starts
# only after them: a loaded host starves its real-Git timing windows.
# Proof of daydream/backends/pi_extension.ts against the pinned Node 24.18.1 / Pi runtime (#2233, #2232).
pi-extension-test:
	bash scripts/check-pi-extension.sh

STATIC_CHECKS = lint deadcode typecheck complexity import-lint arch-lint package-check actionlint check-naming test-scripts pi-extension-test

static:
	$(MAKE) -j $(words $(STATIC_CHECKS)) $(STATIC_CHECKS)

# Naming grep-gate (#1093): fails when a project-owned versioned identifier
# reappears anywhere in tracked files. External tool-protocol version strings
# are allowlisted inline in the script. Runs as part of `make check` so the
# local and CI gates both enforce the neutral-naming decision.
check-naming:
	bash scripts/check-naming.sh

# Install git hooks
hooks:
	ln -sf "$$(git rev-parse --show-toplevel)/scripts/hooks/pre-push" \
	       "$$(git rev-parse --git-path hooks/pre-push)"
	ln -sf "$$(git rev-parse --show-toplevel)/scripts/hooks/pre-commit" \
	       "$$(git rev-parse --git-path hooks/pre-commit)"
	@echo "Pre-push hook installed"
	@echo "Pre-commit hook installed"
