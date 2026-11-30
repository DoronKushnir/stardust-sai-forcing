"""The numbers of the four manuscript tables (manuscript_tables/, review markers stripped) must appear in the
tables that scripts/paper2_tables.py generates from the records.  Run after `python reproduce.py` (any tier),
which seeds outputs/ with the records."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_manuscript_tables_follow_from_the_records():
    assert (ROOT / "outputs" / "paper2" / "error_budget.json").exists(), "run `python reproduce.py` first"
    r = subprocess.run([sys.executable, "scripts/paper2_tables.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:]
    assert r.stdout.count(" 0 problems") == 4, r.stdout[-2000:]
