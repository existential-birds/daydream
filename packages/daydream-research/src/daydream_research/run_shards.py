"""Research-side views of core run shards: untyped record values and the shard file-name pattern."""

from __future__ import annotations

import re
from typing import Any

Record = dict[str, Any]
RECORD_NAME = re.compile(r"[0-9a-f]{64}\.jsonl")
