"""Shared pytest options: `--runslow` enables tests marked slow; tests can add report lines
that are printed in the terminal summary (shown even under -q and without -s).
`--report-json PATH` also writes every test's outcome and report lines to PATH (the input of
bench/figures/table_oracles.py)."""

import json
import os
import platform
from datetime import date

import pytest

try:
    from hypothesis import settings
except ImportError:  # hypothesis is a dev dependency
    settings = None

if settings is not None:
    # ci: the default, also used on hosted runners; deep: HYPOTHESIS_PROFILE=deep for local runs
    settings.register_profile("ci", max_examples=500, deadline=None)
    settings.register_profile("deep", max_examples=5000, deadline=None)
    settings.load_profile(os.getenv("HYPOTHESIS_PROFILE", "ci"))

REPORT_LINES: list[str] = []
LINES_BY_TEST: dict[str, list[str]] = {}
OUTCOMES: dict[str, dict] = {}


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False, help="run tests marked slow")
    parser.addoption("--report-json", default=None, help="write outcomes and report lines here")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="slow: pass --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def report(request):
    lines = LINES_BY_TEST.setdefault(request.node.nodeid, [])

    def add(line: str) -> None:
        REPORT_LINES.append(line)
        lines.append(line)

    return add


def pytest_runtest_logreport(report):
    # A test's outcome is its call phase, or the setup phase when that failed or skipped.
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        OUTCOMES[report.nodeid] = {"outcome": report.outcome,
                                   "duration_s": round(report.duration, 3)}  # fmt: skip
    elif report.when == "teardown" and report.outcome == "failed":
        OUTCOMES.setdefault(report.nodeid, {"duration_s": 0.0})["outcome"] = "failed"


def pytest_sessionfinish(session, exitstatus):
    path = session.config.getoption("--report-json")
    if not path:
        return
    counts: dict[str, int] = {}
    for o in OUTCOMES.values():
        counts[o["outcome"]] = counts.get(o["outcome"], 0) + 1
    tests = [{"nodeid": k, **v, "lines": LINES_BY_TEST.get(k, [])}
             for k, v in sorted(OUTCOMES.items())]  # fmt: skip
    out = {"schema": "slipstream.pytest_report/v1", "date": date.today().isoformat(),
           "args": [str(a) for a in session.config.invocation_params.args],
           "python": platform.python_version(), "exitstatus": int(exitstatus),
           "counts": counts, "tests": tests}  # fmt: skip
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")


def pytest_terminal_summary(terminalreporter):
    if REPORT_LINES:
        terminalreporter.section("measurements")
        for line in REPORT_LINES:
            terminalreporter.write_line(line)
