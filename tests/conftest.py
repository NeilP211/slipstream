"""Shared pytest options: `--runslow` enables tests marked slow; tests can add report lines
that are printed in the terminal summary (shown even under -q and without -s)."""

import os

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


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False, help="run tests marked slow")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="slow: pass --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def report():
    return REPORT_LINES.append


def pytest_terminal_summary(terminalreporter):
    if REPORT_LINES:
        terminalreporter.section("measurements")
        for line in REPORT_LINES:
            terminalreporter.write_line(line)
