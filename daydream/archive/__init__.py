"""Publish frozen run artifacts, a manifest, and a cross-project SQLite index.

``finalize_archive_run`` assembles a complete attested bundle for exactly one
destination: the private ``--dump-artifacts`` stage when a dump is requested,
otherwise transactionally under ``get_archive_dir()/runs/{session_id}``.
Failure raises ``ArchiveFinalizationError`` and removes this attempt's outputs.
"""

from daydream.archive.errors import (
    ArchiveFinalizationError as ArchiveFinalizationError,
    ArchiveIntegrityError as ArchiveIntegrityError,
    ArchivePublicationError as ArchivePublicationError,
)
from daydream.archive.finalize import (
    finalize_archive_run as finalize_archive_run,
    get_archive_dir as get_archive_dir,
)
