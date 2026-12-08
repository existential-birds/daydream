"""Unit tests for daydream.tree_sitter_index line classification and definitions."""

from typing import TYPE_CHECKING

from daydream import tree_sitter_index
from daydream.tree_sitter_index import (
    TERMINAL_MACRO_NAMES,
    branch_statement_lines,
    definitions_in_file,
    is_branch_line,
    is_terminal_line,
)

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

# Literal line outcomes exercise branch and terminal classification through real grammars.

RUST_CF = b'''use std::fs;
use std::process;

fn f(a: bool, b: bool, v: Option<i32>, items: &[i32]) -> Result<i32, std::io::Error> {
    if a {
        return Ok(1);
    } else if b {
        return Ok(2);
    } else {
        std::process::exit(1);
    }
    while a {
        break;
    }
    for i in items {
        continue;
    }
    loop {
        break;
    }
    match v {
        Some(1) => panic!("x"),
        Some(_) => unreachable!(),
        None => todo!(),
    }
    if let Some(x) = v {
        println!("{}", x);
    }
    let _s = fs::read_to_string("f")?;
    if
        let Some(x) = v
    {
        process::exit(1);
    }
    if b {
        std::process::abort();
    }
    process::abort();
    Ok(0)
}
'''

# TypeScript, TSX and JavaScript share tree-sitter-typescript grammars and probe source.


def _terminal_lines(language_id: str | None, source: bytes) -> list[int]:
    rows = source.split(b"\n")
    return [n + 1 for n in range(len(rows)) if is_terminal_line(language_id, source, n + 1)]


def _defs(repo_root: Path, path: str) -> set[tuple[str, int, int, str]]:
    return {
        (str(d["name"]), int(str(d["line"])), int(str(d["end_line"])), str(d["kind"]))
        for d in definitions_in_file(repo_root, path)
    }


def test_definitions_in_file_rust_covers_every_item_kind_and_skips_unreadable_files(tmp_path: Path) -> None:
    (tmp_path / "defs.rs").write_text(
        "pub struct Widget {\n"
        "\tpub n: u32,\n"
        "}\n"
        "\n"
        "pub enum Color {\n"
        "\tRed,\n"
        "}\n"
        "\n"
        "pub trait Draw {\n"
        "\tfn draw(&self);\n"
        "}\n"
        "\n"
        "pub type Alias = u32;\n"
        "\n"
        "pub mod inner {\n"
        "\tpub fn deep() {}\n"
        "}\n"
        "\n"
        "pub union U {\n"
        "\ta: u32,\n"
        "}\n"
        "\n"
        "pub fn top() -> u32 {\n"
        "\t1\n"
        "}\n"
    )
    assert _defs(tmp_path, "defs.rs") == {
        ("Widget", 1, 3, "class"), ("Color", 5, 7, "class"), ("Draw", 9, 11, "class"),
        ("draw", 10, 10, "function"),  # function_signature_item inside the trait
        ("Alias", 13, 13, "type"), ("inner", 15, 17, "module"), ("deep", 16, 16, "function"), ("U", 19, 21, "class"),
        ("top", 23, 25, "function"),
    }
    assert definitions_in_file(tmp_path, "nope.ts") == []
    (tmp_path / "notes.md").write_text("# not code\n")
    assert definitions_in_file(tmp_path, "notes.md") == []


def test_statement_classification_without_a_grammar_uses_keywords_or_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert branch_statement_lines("elixir", b"if x do\n  1\nend\n") == []
    elixir = b"defmodule M do\n  if x do\n    1\n  end\nend\n"
    for language_id in (None, "elixir"):
        assert is_branch_line(language_id, elixir, 2) is True
        assert is_branch_line(language_id, elixir, 3) is False
    # Out-of-range and non-positive lines are answers, not errors.
    assert is_branch_line(None, elixir, 999) is False
    assert is_branch_line(None, elixir, 0) is False
    raising = b"defmodule M do\n  raise \"no\"\n  x = 1\nend\n"
    for language_id in (None, "elixir"):
        assert is_terminal_line(language_id, raising, 2) is True
        assert is_terminal_line(language_id, raising, 3) is False
    assert is_terminal_line(None, raising, 999) is False

    # Uncached, so the missing parser neither hits nor pollutes the shared index cache.
    monkeypatch.setattr(tree_sitter_index.index, "file_index", tree_sitter_index.file_index.__wrapped__)
    monkeypatch.setattr(tree_sitter_index.index, "get_parser", lambda _language_id: None)
    source = b"def resolve():\n    result = compute()\n"

    assert not tree_sitter_index.is_executable_statement_line("python", source, 2)
    assert not tree_sitter_index.is_executable_statement_line("elixir", b"  work()\n", 1)
    assert not tree_sitter_index.is_executable_statement_line(None, b"  work()\n", 1)
    assert not tree_sitter_index.is_executable_statement_line(None, source, 0)
    assert not tree_sitter_index.is_executable_statement_line(None, source, 999)

def test_terminal_lines_rust_return_exit_abort_and_panic_macros() -> None:
    # 6/8 return, 10 std::process::exit, 22 panic!, 23 unreachable!, 24 todo!,
    # 33 process::exit, 36 std::process::abort, 38 process::abort.
    assert _terminal_lines("rust", RUST_CF) == [6, 8, 10, 22, 23, 24, 33, 36, 38]
    assert is_terminal_line("rust", RUST_CF, 27) is False
    assert "println" not in TERMINAL_MACRO_NAMES
    assert TERMINAL_MACRO_NAMES == frozenset({"panic", "unreachable", "todo", "unimplemented"})
