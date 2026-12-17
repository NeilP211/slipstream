"""Replay trace format (input parser) and report validator, schema slipstream.replay/v1."""

import json

import pytest

from slipstream.core import trace
from slipstream.core.trace import TraceError, parse_lines


def line(**kw) -> str:
    base = {
        "session_id": "s0",
        "prompt_token_ids": [1, 2, 3],
        "max_new_tokens": 4,
        "tokenizer": "toy",
    }
    base.update(kw)
    return json.dumps({k: v for k, v in base.items() if v is not None})


def test_parse_minimal_and_defaults():
    calls = parse_lines([line(), "", "   ", line(session_id="s1", call_id="c9")])
    assert [c.call_id for c in calls] == ["L0", "c9"]  # zero-based physical line number
    assert calls[1].line == 3
    c = calls[0]
    assert c.prompt_token_ids == (1, 2, 3)
    assert c.max_new_tokens == 4
    assert c.arrival_s is None and c.output_token_ids is None


def test_unknown_keys_are_ignored():
    calls = parse_lines([line(extra={"a": 1}, note="format example")])
    assert len(calls) == 1


@pytest.mark.parametrize(
    "bad",
    [
        line(session_id=None),
        line(prompt_token_ids=None),
        line(max_new_tokens=None),
        line(tokenizer=None),
        line(prompt_token_ids=[]),
        line(prompt_token_ids=[1, -2]),
        line(prompt_token_ids=[1, 2.5]),
        line(prompt_token_ids=[1, True]),
        line(prompt_token_ids="1 2 3"),
        line(max_new_tokens=0),
        line(max_new_tokens=2.0),
        line(session_id=5),
        line(arrival_s=-1),
        line(arrival_s="soon"),
        line(output_token_ids=[1, -1]),
        line(call_id=7),
        "not json",
        "[1, 2]",
    ],
)
def test_rejects_bad_lines(bad):
    with pytest.raises(TraceError):
        parse_lines([bad])


def test_arrival_present_on_all_or_none():
    parse_lines([line(arrival_s=0), line(arrival_s=1.5)])
    with pytest.raises(TraceError, match="arrival_s"):
        parse_lines([line(arrival_s=0), line()])


def test_tokenizer_must_agree():
    with pytest.raises(TraceError, match="tokenizer"):
        parse_lines([line(), line(tokenizer="other")])


def test_duplicate_call_ids_rejected():
    with pytest.raises(TraceError, match="duplicate"):
        parse_lines([line(call_id="a"), line(call_id="a")])


def test_empty_trace_rejected():
    with pytest.raises(TraceError):
        parse_lines(["", "\n"])


def test_empty_output_ids_are_distinct_from_omitted_output():
    empty, free = parse_lines([line(output_token_ids=[]), line()])
    assert empty.output_token_ids == ()
    assert free.output_token_ids is None


def test_rejects_explicit_null_output_token_ids():
    raw = (
        '{"session_id": "s0", "prompt_token_ids": [7], "max_new_tokens": 2, '
        '"tokenizer": "toy", "output_token_ids": null}'
    )
    with pytest.raises(TraceError, match="output_token_ids must be an array of int"):
        parse_lines([raw])


# report validator


def row(**kw) -> dict:
    base = {
        "call_id": "L0",
        "session_id": "s0",
        "prompt_tokens": 40,
        "cached_tokens": 32,
        "computed_tokens": 8,
        "output_tokens": 4,
        "arrival_s": 0.0,
        "queue_s": 0.0,
        "ttft_s": 0.01,
        "total_s": 0.02,
        "finish_reason": "length",
        "preemptions": 0,
        "recomputed_tokens": 0,
        "error": None,
        "simulated": True,
    }
    base.update(kw)
    return base


def test_valid_row_passes():
    assert trace.validate_report_rows([row()], block_size=16) == []


@pytest.mark.parametrize(
    "bad",
    [
        row(cached_tokens=40, computed_tokens=0),  # whole prompt cached
        row(cached_tokens=30, computed_tokens=10),  # not a block multiple
        row(computed_tokens=9),  # does not add up
        row(finish_reason="done"),
        row(simulated="yes"),
        row(output_tokens=-1),
        row(ttft_s=None),  # only error rows may lack timings
        row(error="boom"),  # error set without finish_reason error
        row(finish_reason="error", error=None),
        row(total_s=0.001),  # last token before the first
        row(ttft_s=-0.5),
    ],
)
def test_bad_rows_fail(bad):
    assert trace.validate_report_rows([bad], block_size=16)


def test_missing_key_fails():
    r = row()
    del r["queue_s"]
    assert trace.validate_report_rows([r])


def test_error_row_may_lack_timings():
    r = row(
        finish_reason="error", error="too long", cached_tokens=0, computed_tokens=40,
        output_tokens=0, queue_s=None, ttft_s=None, total_s=None,
    )
    assert trace.validate_report_rows([r], block_size=16) == []


def test_require_simulated_flag():
    assert trace.validate_report_rows([row(simulated=False)], simulated=True)
    assert trace.validate_report_rows([row()], simulated=True) == []


def test_validate_cli(tmp_path, capsys):
    good = tmp_path / "good.jsonl"
    good.write_text(json.dumps(row()) + "\n" + json.dumps(row(call_id="L1")) + "\n")
    assert trace.main(["validate", str(good)]) == 0
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(row(cached_tokens=41)) + "\n")
    assert trace.main(["validate", str(bad)]) == 1
    assert "cached_tokens" in capsys.readouterr().err
    sim = tmp_path / "sim.jsonl"
    sim.write_text(json.dumps(row(simulated=False)) + "\n")
    assert trace.main(["validate", str(sim)]) == 1  # a fake report must say simulated on every line
    assert trace.main(["validate", str(sim), "--real"]) == 0
    dup = tmp_path / "dup.jsonl"
    dup.write_text(json.dumps(row()) + "\n" + json.dumps(row()) + "\n")
    assert trace.main(["validate", str(dup)]) == 1
