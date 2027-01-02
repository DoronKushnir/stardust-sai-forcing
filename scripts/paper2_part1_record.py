"""paper2_part1_record.py -- the Part-1 record that Paper 2 quotes, pinned (referee report 6, comment 8).

The adopted single-sounding thresholds of Part 1 are read from ONE bundled file,
    outputs/paper1/restored_results_adopted_part1.json ,
a byte copy of outputs/restored_results_adopted.json of the Part-1 repository (stardust-sai-monitor, unchanged since
its commit 04880bb, 'Round 127'; 3-sigma thresholds 0.105 / 0.271 / 0.546 / 0.139 Tg).  Its SHA-256 is checked on every
load.  No file outside this repository is read by default.

    PART1_ADOPTED=<path>   reads another record instead (explicit override; the hash is then not checked and the
                           path is stored in the records that use it).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

_PARENT = Path(__file__).resolve().parent.parent
BUNDLED = _PARENT / "outputs" / "paper1" / "restored_results_adopted_part1.json"
SHA256 = "2e88c31df077b5eb9adf92a10205aec81390e1b6ab94342da2c9789199909746"


def path() -> Path:
    o = os.environ.get("PART1_ADOPTED")
    return Path(o) if o else BUNDLED


def source() -> str:
    if os.environ.get("PART1_ADOPTED"):
        return f"PART1_ADOPTED override: {path()} (hash not checked)"
    return f"outputs/paper1/{BUNDLED.name} materials.base (Part 1 adopted model; sha256 {SHA256[:12]})"


def materials() -> dict:
    p = path()
    raw = p.read_bytes()
    if not os.environ.get("PART1_ADOPTED"):
        h = hashlib.sha256(raw).hexdigest()
        if h != SHA256:
            raise RuntimeError(f"{p} does not have the pinned SHA-256 ({h[:12]} instead of {SHA256[:12]})")
    return json.loads(raw)["materials"]
