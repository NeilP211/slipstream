"""The README number check: every number in the prose must equal a value in the results files
at the precision it is written with (units scale the value first)."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench" / "figures"))
import check_readme_numbers as crn  # noqa: E402

FIX = ROOT / "tests" / "core" / "fixtures" / "check_numbers"
RESULTS = FIX / "results"


def nums(text):
    return [(n.text, n.unit) for n in crn.extract_numbers(text)]


def test_correct_fixture_passes():
    misses, checked = crn.check([FIX / "README_good.md"], RESULTS)
    assert misses == []
    assert checked >= 15  # the fixture has that many prose numbers; none may be skipped silently


def test_planted_wrong_number_fails():
    misses, _ = crn.check([FIX / "README_bad.md"], RESULTS)
    assert [(m.num.text, m.num.unit, m.num.line) for m in misses] == [("425.2", "MiB", 5)]


def test_cli_exit_codes():
    script = str(ROOT / "bench" / "figures" / "check_readme_numbers.py")
    good = subprocess.run([sys.executable, script, "--results", str(RESULTS), "--docs",
                           str(FIX / "README_good.md")], capture_output=True, text=True)
    assert good.returncode == 0, good.stdout + good.stderr
    bad = subprocess.run([sys.executable, script, "--results", str(RESULTS), "--docs",
                          str(FIX / "README_bad.md")], capture_output=True, text=True)
    assert bad.returncode == 1
    assert "425.2" in bad.stdout
    missing = subprocess.run([sys.executable, script, "--results", str(RESULTS), "--docs",
                              str(FIX / "nope.md")], capture_output=True, text=True)
    assert missing.returncode == 2


def test_extraction_skips_code_dates_versions_identifiers_and_links():
    text = ("`9.9` 2026-12-20 mlx 0.32.5 Qwen3-0.6B B8 p99 1x1024 + 7x128 899c855 "
            "[x](https://e.com/77) ok 4.5")
    assert nums(text) == [("4.5", None)]
    assert nums("```\n123\n```\nafter 7") == [("7", None)]


def test_extraction_reads_units_signs_and_separators():
    got = nums("a -9.4% b 1,052.0 MiB c (2.42x) d 37.65 ms e 2 s, f 3.1 req/s.")
    assert got == [("-9.4", "%"), ("1,052.0", "MiB"), ("2.42", "x"), ("37.65", "ms"),
                   ("2", "s"), ("3.1", "req/s")]
    assert [n.value for n in crn.extract_numbers("-9.4% and 1,052.0")] == [-9.4, 1052.0]


def test_match_uses_the_written_precision():
    idx = crn.ValueIndex([435.2268, 0.0942, 1103085664])
    ok = {t: idx.match(crn.extract_numbers(t)[0]) for t in
          ["435.2", "435.23", "435", "435.25", "435.3", "9.4%", "9%", "9.5%", "1052.0 MiB",
           "1.1 GB", "1.2 GB"]}
    assert ok == {"435.2": True, "435.23": True, "435": True, "435.25": False, "435.3": False,
                  "9.4%": True, "9%": True, "9.5%": False, "1052.0 MiB": True,
                  "1.1 GB": True, "1.2 GB": False}


def test_values_include_numeric_keys_and_skip_booleans(tmp_path):
    (tmp_path / "a.json").write_text('{"batches": {"16": {"ok": true, "x": [1.5, null]}}}')
    assert sorted(crn.collect_values(tmp_path)) == [1.5, 16.0]
