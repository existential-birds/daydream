"""Unit tests for daydream.tree_sitter_index definitions."""

from daydream.tree_sitter_index import definitions_in_source


def _defs(path: str, source: bytes) -> set[tuple[str, int, int]]:
    return {(str(d["name"]), int(str(d["line"])), int(str(d["end_line"]))) for d in definitions_in_source(path, source)}


def test_definitions_in_source_rust_covers_every_item_kind_and_skips_unknown_languages() -> None:
    source = (
        b"pub struct Widget {\n"
        b"\tpub n: u32,\n"
        b"}\n"
        b"\n"
        b"pub enum Color {\n"
        b"\tRed,\n"
        b"}\n"
        b"\n"
        b"pub trait Draw {\n"
        b"\tfn draw(&self);\n"
        b"}\n"
        b"\n"
        b"pub type Alias = u32;\n"
        b"\n"
        b"pub mod inner {\n"
        b"\tpub fn deep() {}\n"
        b"}\n"
        b"\n"
        b"pub union U {\n"
        b"\ta: u32,\n"
        b"}\n"
        b"\n"
        b"pub fn top() -> u32 {\n"
        b"\t1\n"
        b"}\n"
    )
    assert _defs("defs.rs", source) == {
        ("Widget", 1, 3), ("Color", 5, 7), ("Draw", 9, 11),
        ("draw", 10, 10),  # function_signature_item inside the trait
        ("Alias", 13, 13), ("inner", 15, 17), ("deep", 16, 16), ("U", 19, 21), ("top", 23, 25),
    }
    assert definitions_in_source("notes.md", b"# not code\n") == []
