"""Pi mock processes: the prompt travels as an @file attachment, so stdin is None."""

from pathlib import Path

from tests.harness.fake_cli_process import bind_replay

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures" / "pi_jsonl"

make_mock_process, make_mock_process_from_fixture = bind_replay(FIXTURES_DIR, writable_stdin=False)
