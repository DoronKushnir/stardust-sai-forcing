"""compare_records.py -- compare regenerated records with the reference records of the paper.

Usage: python tools/compare_records.py [--rtol 1e-6] [name ...]
With no names, every file of records/reference/outputs/ that exists under outputs/ is compared.
JSON: recursive numeric comparison (relative tolerance, absolute floor 1e-12); strings and structure must agree,
except under the keys listed in IGNORE (run metadata).  CSV: numeric comparison cell by cell.  TeX: exact text.
Exit status 1 if any file differs.

Each file is labelled by how the copy under outputs/ was obtained (logs/record_kinds.json, written by reproduce.py):
'fresh' (calculated in the run from the input data), 'cached' (recomputed in the run from stored records or cached
points), 'seeded' (the reference copy, untouched by the run: agreement is trivial).  The summary gives the three counts
separately.  Without that file (the comparison called by hand) the label is 'unknown'.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "records" / "reference" / "outputs"
NEW = ROOT / "outputs"
IGNORE = {"elapsed_s", "runtime_s", "runtime_min", "date", "timestamp", "host", "python", "wall_s"}
ATOL = 1e-12


def cmp_json(a, b, path, rtol, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in IGNORE:
                continue
            if k not in a or k not in b:
                out.append((path + "/" + k, "key only in " + ("reference" if k in a else "new"), math.inf)); continue
            cmp_json(a[k], b[k], path + "/" + str(k), rtol, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, f"length {len(a)} vs {len(b)}", math.inf)); return
        for i, (x, y) in enumerate(zip(a, b)):
            cmp_json(x, y, f"{path}[{i}]", rtol, out)
    elif isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        if a != b:
            out.append((path, f"{a!r} vs {b!r}", math.inf))
    else:
        x, y = float(a), float(b)
        if math.isnan(x) and math.isnan(y):
            return
        d = abs(x - y)
        if d > ATOL and d > rtol * max(abs(x), abs(y)):
            out.append((path, f"{x!r} vs {y!r}", d / max(abs(x), abs(y), ATOL)))


def cmp_csv(pa: Path, pb: Path, rtol, out):
    la, lb = pa.read_text().splitlines(), pb.read_text().splitlines()
    if len(la) != len(lb):
        out.append((pa.name, f"{len(la)} vs {len(lb)} lines", math.inf)); return
    for i, (x, y) in enumerate(zip(la, lb)):
        if x == y:
            continue
        cx, cy = x.replace(",", " ").split(), y.replace(",", " ").split()
        if len(cx) != len(cy):
            out.append((f"line {i + 1}", "cell count", math.inf)); continue
        for u, v in zip(cx, cy):
            try:
                fu, fv = float(u), float(v)
            except ValueError:
                if u != v:
                    out.append((f"line {i + 1}", f"{u} vs {v}", math.inf))
                continue
            d = abs(fu - fv)
            if d > ATOL and d > rtol * max(abs(fu), abs(fv)):
                out.append((f"line {i + 1}", f"{u} vs {v}", d / max(abs(fu), abs(fv), ATOL)))


def main() -> int:
    args = sys.argv[1:]; rtol = 1e-6
    if "--rtol" in args:
        i = args.index("--rtol"); rtol = float(args[i + 1]); del args[i:i + 2]
    files = [REF / a for a in args] if args else sorted(p for p in REF.rglob("*") if p.suffix in (".json", ".csv", ".tex"))
    bad = 0; n = 0
    kf = ROOT / "logs" / "record_kinds.json"
    meta = json.load(open(kf)) if kf.exists() else None
    count = {"fresh": [0, 0], "cached": [0, 0], "seeded": [0, 0], "unknown": [0, 0]}      # [compared, differ]
    for pr in files:
        rel = pr.relative_to(REF); pn = NEW / rel
        if not pn.exists():
            print(f"MISSING  {rel}"); bad += 1; continue
        out = []
        if pr.suffix == ".json":
            cmp_json(json.load(open(pr)), json.load(open(pn)), "", rtol, out)
        elif pr.suffix == ".csv":
            cmp_csv(pr, pn, rtol, out)
        else:
            if pr.read_text() != pn.read_text():
                out.append(("text", "differs", math.inf))
        n += 1
        k = "unknown" if meta is None else meta["kind"].get(str(rel), "seeded" if meta.get("seeded", True) else "unknown")
        count[k][0] += 1
        if out:
            bad += 1; count[k][1] += 1
            worst = max(out, key=lambda t: t[2])
            print(f"DIFFERS  [{k:7s}] {rel}: {len(out)} values, worst {worst[0]} ({worst[1]})")
        else:
            print(f"ok       [{k:7s}] {rel}")
    print(f"{n} files compared at rtol {rtol:g}, {bad} differ or are missing"
          + (f" (tier '{meta['tier']}')" if meta else ""))
    print(f"  fresh  (calculated in this run from the input data):            {count['fresh'][0]:3d} compared, {count['fresh'][1]} differ")
    print(f"  cached (recomputed from stored records or cached points):       {count['cached'][0]:3d} compared, {count['cached'][1]} differ")
    print(f"  seeded (reference copies, not regenerated; agreement trivial):  {count['seeded'][0]:3d} compared, {count['seeded'][1]} differ"
          + (f"\n  unknown (no logs/record_kinds.json; run through reproduce.py): {count['unknown'][0]:3d} compared, {count['unknown'][1]} differ" if count["unknown"][0] else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
