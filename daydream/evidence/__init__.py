"""Local run evidence: typed append-only journals, one attempt reducer, recorder and lifecycle scopes.

Records are canonical typed JSONL (``models``); ``journal`` owns their encoding, verification, document
references and view; ``steps`` shapes redacted transcript steps; ``accumulator`` is the single reducer
of backend events; ``recorder`` owns documents and signal snapshots; ``lifecycle`` brackets phases,
dispatches and forks. Tracing (:mod:`daydream.observability`) depends on this package, never the reverse.
"""
