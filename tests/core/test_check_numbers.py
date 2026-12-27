"""The README number check: every number is bound to one field of one result file, so a wrong number
fails even when the same value stands somewhere else in the results."""

import functools
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench" / "figures"))
import check_readme_numbers as crn  # noqa: E402
import claims  # noqa: E402
from numbers_in_text import extract_numbers  # noqa: E402

QUIET, FOLLOWUP_RUNS = ROOT / "results" / "quiet", ROOT / "results" / "followup"
README, RESULTS, FOLLOWUP = "README.md", "docs/RESULTS.md", "docs/FOLLOWUP.md"


@pytest.fixture(scope="module")
def expected() -> dict[str, list[str]]:
    return crn.expected(QUIET, FOLLOWUP_RUNS)


def nums(text):
    return [(n.text, n.unit) for n in extract_numbers(text)]


@pytest.mark.parametrize("doc", [README, RESULTS, FOLLOWUP])
def test_the_committed_documents_agree_with_the_results(doc, expected):
    text = crn.document(doc)
    assert crn.problems(text, expected[doc]) == []
    assert len(extract_numbers(text)) >= 50


@functools.cache
def values_in_results() -> set[str]:
    """Every number of the two result sets, rounded to 0 to 3 digits, and in MiB."""
    out: set[str] = set()

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, int | float) and not isinstance(x, bool):
            out.update((*(f"{x:.{n}f}" for n in range(4)), f"{x / 2**20:.0f}"))

    for f in (*QUIET.rglob("*.json"), *FOLLOWUP_RUNS.rglob("*.json")):
        walk(json.loads(f.read_text()))
    return out


@pytest.mark.parametrize(
    ("doc", "right", "wrong"),
    [
        (README, "needs 2113 MiB", "needs 1000 MiB"),
        (README, "a ratio of 1.75", "a ratio of 2.00"),
        (README, "| | 8 | 128.8 |", "| | 8 | 149.6 |"),
        (README, "0.386 requests", "0.420 requests"),
        (README, "66.1 (over budget)", "66.1"),
        (RESULTS, "| B8 T1024 | 1.53 | 1.99 |", "| B8 T1024 | 1.30 | 1.99 |"),
        (RESULTS, "ratio 1.75", "ratio 1.54"),
        (RESULTS, "25 of the\n  94 points", "24 of the\n  94 points"),
        (RESULTS, "1.036 s against 4.281 s", "1.646 s against 4.281 s"),
        (README, "at least 1.54", "at least 1.68"),
        (README, "15 of 1500", "17 of 1500"),
        (README, "(p99 1.998 s)", "(p99 1.979 s)"),
        (RESULTS, "| 1.53x to 1.82x", "| 1.53x to 2.19x"),
        (RESULTS, "2.31 to 3.18 s", "1.75 to 3.18 s"),
        (FOLLOWUP, "| 1.998 s (1.75 to 2.13)", "| 1.979 s (1.75 to 2.13)"),
        (FOLLOWUP, "| bfloat16 B8 T2048 | 2.05 | 1.80", "| bfloat16 B8 T2048 | 1.80 | 1.80"),
        (FOLLOWUP, "67.1 / 57.0, 0.85", "67.1 / 57.0, 0.86"),
        (FOLLOWUP, "24.5 minutes", "12.0 minutes"),
    ],
)
def test_another_value_from_the_results_in_the_wrong_place_fails(doc, right, wrong, expected):
    text = crn.document(doc)
    assert right in text
    changed = next((w for r, w in zip(nums(right), nums(wrong), strict=True) if r != w), None)
    assert changed is None or changed[0] in values_in_results()  # the old check let these pass
    assert crn.problems(text.replace(right, wrong, 1), expected[doc])


def test_the_readme_puts_the_registered_outcome_first_and_names_the_changed_setting():
    text = " ".join((ROOT / README).read_text().split())
    rate = text[text.index("**Request rate.**"):text.index("Throughput in output tokens")]
    registered, followup = (rate.index(x) for x in ("Not established", "Follow-up: established"))
    assert registered < followup < rate.index("`--prompt-cache-size 0`")
    assert "narrowly" in rate[followup:] and "not its default" in rate[followup:]


def test_a_changed_baseline_flag_fails(expected):
    """The flag stands in inline code, where the search for unsourced numbers does not look."""
    for doc in (README, RESULTS):
        text = (ROOT / doc).read_text()
        assert crn.problems(text.replace("--prompt-cache-size 0", "--prompt-cache-size 10"),
                            expected[doc])  # fmt: skip


def test_the_design_part_of_the_followup_document_is_not_read_as_results():
    whole, results = (ROOT / FOLLOWUP).read_text(), crn.document(FOLLOWUP)
    at = whole.index("\n## Results (")
    assert results[at:] == whole[at:] and not results[:at].strip()
    assert results.count("\n") == whole.count("\n")  # so the reported line numbers hold


def test_a_number_without_a_source_fails(expected):
    text = (ROOT / README).read_text() + "\nIt is 2.5x faster.\n"
    assert any("2.5 x has no source" in p for p in crn.problems(text, expected[README]))


def test_a_template_may_not_contain_a_number():
    assert claims.say("{a} MiB on `B8 T1024`", a=5) == "5 MiB on `B8 T1024`"
    with pytest.raises(ValueError, match="typed"):
        claims.say("2113 MiB of {a}", a=5)


def test_expected_text_is_found_across_line_breaks_and_not_inside_a_longer_number():
    assert crn.find("ratio 1.7 s", "a ratio\n  1.7 s.") == [(2, 15)]
    assert crn.find("5 ms", "15 ms, 0.5 ms") == []
    assert crn.find("ratio 1.7", "ratio 1.75") == []


def test_cli_exit_codes(tmp_path):
    script = str(ROOT / "bench" / "figures" / "check_readme_numbers.py")
    good = subprocess.run([sys.executable, script], capture_output=True, text=True)
    assert good.returncode == 0, good.stdout + good.stderr
    for flag in ("--results", "--followup"):
        missing = subprocess.run([sys.executable, script, flag, str(tmp_path)],
                                 capture_output=True, text=True)  # fmt: skip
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
