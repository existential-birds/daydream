"""Local run evidence: typed append-only journals, one attempt reducer, recorder and lifecycle scopes.

Records are canonical typed JSONL (``models``); ``journal`` owns their encoding, verification and
the document view; ``accumulator`` is the single reducer of backend events; ``recorder`` owns
documents, forks and snapshots; ``lifecycle`` brackets phases and fan-outs. Tracing
(:mod:`daydream.observability`) depends on this package, never the reverse.
"""
