"""Changed-file enumeration across every non-rename diff shape."""

from __future__ import annotations

from daydream.diff_parser import changed_files


def test_diff_changed_files_handles_modify_add_delete_binary() -> None:
    """Non-rename diff shapes, including quoted paths, emit exactly one path each."""
    mixed = (
        "diff --git a/keep.py b/keep.py\n--- a/keep.py\n+++ b/keep.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
        "diff --git a/new.py b/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+x = 1\n"
        "diff --git a/old.py b/old.py\ndeleted file mode 100644\n--- a/old.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x = 1\n"
        "diff --git a/logo.png b/logo.png\nindex 1234..5678 100644\nBinary files a/logo.png and b/logo.png differ\n"
        'diff --git "a/removed\\tfile.py" "b/removed\\tfile.py"\n'
        'deleted file mode 100644\n--- "a/removed\\tfile.py"\n+++ /dev/null\n@@ -1 +0,0 @@\n-x = 1\n'
        'diff --git "a/logo\\"quoted\\".png" "b/logo\\"quoted\\".png"\nindex 1234..5678 100644\nBinary files differ\n'
    )
    assert changed_files(mixed) == ["keep.py", "new.py", "old.py", "logo.png", "removed\tfile.py", 'logo"quoted".png']
