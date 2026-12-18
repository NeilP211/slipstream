"""Simulated trace replay (`--runner fake`): cache columns, timing modes, report schema, CLI."""

import json
from pathlib import Path

import pytest
from mutants import drop_replay_salt

from slipstream import cli, replay
from slipstream.core import trace
from slipstream.core.fake import ToyLM
from slipstream.replay import ReplayConfig, run_replay

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "trace_small.jsonl"
BS = 16


def write_trace(path: Path, recs: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return path


def by_session(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["session_id"], []).append(r)
    return out


def example_calls():
    return trace.load_trace(EXAMPLE)


def test_example_trace_is_the_documented_shape():
    calls = example_calls()
    assert len(calls) == 12
    assert len({c.session_id for c in calls}) == 3
    assert all(c.arrival_s is not None for c in calls)


@pytest.mark.parametrize("timing", ["auto", "closed"])
def test_second_call_of_a_session_hits_the_cache(timing):
    res = run_replay(EXAMPLE, ReplayConfig(kv_blocks=64, block_size=BS, timing=timing))
    assert trace.validate_report_rows(res.rows, block_size=BS, simulated=True) == []
    for sid, rows in by_session(res.rows).items():
        assert len(rows) == 4, sid
        assert rows[1]["cached_tokens"] > 0, sid
        for r in rows:
            assert r["finish_reason"] in ("length", "forced")
            assert r["preemptions"] == 0
    # the shared system prompt (two full blocks) is a hit across sessions too
    first = [rows[0] for rows in by_session(res.rows).values()]
    assert first[0]["cached_tokens"] == 0
    assert all(r["cached_tokens"] >= 2 * BS for r in first[1:])
    assert res.summary["hit_ratio"] > 0


@pytest.mark.parametrize("timing", ["auto", "closed"])
def test_evict_none_never_hits(timing):
    res = run_replay(EXAMPLE, ReplayConfig(kv_blocks=64, block_size=BS, evict="none",
                                           timing=timing))
    assert [r["cached_tokens"] for r in res.rows] == [0] * 12
    assert all(r["computed_tokens"] == r["prompt_tokens"] for r in res.rows)
    assert res.summary["hit_ratio"] == 0


def two_turn_trace(tmp_path: Path, forced: bool) -> Path:
    p1 = list(range(200, 240))  # 40 tokens
    o1 = list(range(500, 530))  # 30 recorded output tokens; the toy LM (vocab 16) never makes them
    p2 = p1 + o1 + list(range(300, 310))
    recs = [
        {"session_id": "s", "tokenizer": "t", "prompt_token_ids": p1, "max_new_tokens": 30},
        {"session_id": "s", "tokenizer": "t", "prompt_token_ids": p2, "max_new_tokens": 5},
    ]
    if forced:
        recs[0]["output_token_ids"] = o1
    return write_trace(tmp_path / f"two_{forced}.jsonl", recs)


def test_teacher_forced_output_is_reused_by_the_next_call(tmp_path):
    cfg = ReplayConfig(kv_blocks=64, block_size=BS)
    free = run_replay(two_turn_trace(tmp_path, forced=False), cfg).rows
    forced = run_replay(two_turn_trace(tmp_path, forced=True), cfg).rows
    # free running: the toy output differs from what call 2 holds, so only prompt blocks match
    assert free[1]["cached_tokens"] == (40 // BS) * BS == 32
    assert free[0]["finish_reason"] == "length" and free[0]["output_tokens"] == 30
    # forced: positions 0 .. 68 hold KV (the last output token is never fed), so blocks 0 to 3
    # are published and call 2 reuses 64 tokens, 24 of them covering the forced output
    assert forced[0]["finish_reason"] == "forced" and forced[0]["output_tokens"] == 30
    assert forced[1]["cached_tokens"] == ((40 + 30 - 1) // BS) * BS == 64
    assert forced[1]["cached_tokens"] > forced[0]["prompt_tokens"]


def test_empty_recorded_output_is_rejected_without_caching_a_continuation(tmp_path):
    call = {"session_id": "s", "tokenizer": "t", "max_new_tokens": 2}
    continuation = ToyLM().generate([7], 2)
    path = write_trace(tmp_path / "empty.jsonl", [
        call | {"prompt_token_ids": [7], "output_token_ids": []},
        call | {"prompt_token_ids": [7, *continuation]},
    ])
    res = run_replay(path, ReplayConfig(block_size=2))
    rejected, free = res.rows
    assert rejected["finish_reason"] == "error" and "empty" in rejected["error"]
    assert rejected["output_tokens"] == 0 and rejected["ttft_s"] is None
    assert free["cached_tokens"] == 0 and free["output_tokens"] == 2
    assert res.summary["totals"]["output_tokens"] == 2
    assert trace.validate_report_rows(res.rows, block_size=2) == []


def test_example_forced_sessions_reuse_output_blocks():
    calls = example_calls()
    res = run_replay(EXAMPLE, ReplayConfig(kv_blocks=64, block_size=BS, timing="closed"))
    rows = {r["call_id"]: r for r in res.rows}
    nxt = {}
    for c in calls:
        nxt.setdefault(c.session_id, []).append(c)
    checked = beyond_prompt = 0
    for seq in nxt.values():
        for a, b in zip(seq, seq[1:], strict=False):
            filled = len(a.prompt_token_ids) + len(a.output_token_ids or ()) - 1
            if a.output_token_ids is not None:
                assert rows[b.call_id]["cached_tokens"] == min(
                    (filled // BS) * BS, ((len(b.prompt_token_ids) - 1) // BS) * BS)
                checked += 1
                if rows[b.call_id]["cached_tokens"] > (len(a.prompt_token_ids) // BS) * BS:
                    beyond_prompt += 1
            else:
                assert rows[b.call_id]["cached_tokens"] == (len(a.prompt_token_ids) // BS) * BS
    assert checked == 6
    assert beyond_prompt >= 3  # turns where reuse reaches into the previous call's output


def test_cached_tokens_never_cover_the_whole_prompt(tmp_path):
    p = list(range(64))  # exactly four blocks
    recs = [{"session_id": "s", "tokenizer": "t", "prompt_token_ids": p, "max_new_tokens": 2}] * 2
    rows = run_replay(write_trace(tmp_path / "t.jsonl", recs), ReplayConfig(block_size=BS)).rows
    assert rows[1]["cached_tokens"] == 48


def test_replay_is_deterministic():
    a = run_replay(EXAMPLE, ReplayConfig(kv_blocks=64))
    b = run_replay(EXAMPLE, ReplayConfig(kv_blocks=64))
    assert a.rows == b.rows


def test_arrival_timing_releases_at_scaled_arrival():
    res = run_replay(EXAMPLE, ReplayConfig(kv_blocks=64, timing="arrival", speed=2.0))
    calls = {c.call_id: c for c in example_calls()}
    for r in res.rows:
        assert r["arrival_s"] == pytest.approx(calls[r["call_id"]].arrival_s / 2.0)
    assert res.summary["timing_resolved"] == "arrival"


def test_arrival_during_step_includes_wait_until_next_step(tmp_path):
    call = {"session_id": "s", "tokenizer": "t", "max_new_tokens": 1, "prompt_token_ids": [1]}
    path = write_trace(tmp_path / "a.jsonl", [call | {"arrival_s": t} for t in (0, 0.002)])
    res = run_replay(path, ReplayConfig(speed=2))
    first, second = res.rows
    step = first["total_s"]
    assert step > 0.001
    assert second["arrival_s"] == 0.001
    assert second["queue_s"] == pytest.approx(step - 0.001)
    assert second["ttft_s"] == second["total_s"] == pytest.approx(2 * step - 0.001)
    assert res.summary["ttft_s"]["p50"] == pytest.approx((3 * step - 0.001) / 2)


def test_closed_timing_keeps_sessions_sequential(tmp_path):
    recs = []
    for k in range(5):
        for s in range(3):
            recs.append({"session_id": f"s{s}", "tokenizer": "t", "max_new_tokens": 6,
                         "prompt_token_ids": [s] * 20 + list(range(k * 10))})
    path = write_trace(tmp_path / "c.jsonl", recs)
    for conc in (1, 2, 8):
        rows = run_replay(path, ReplayConfig(timing="closed", concurrency=conc)).rows
        for srows in by_session(rows).values():
            for a, b in zip(srows, srows[1:], strict=False):
                assert b["arrival_s"] >= a["arrival_s"] + a["total_s"] - 1e-12
        starts = sorted((r["arrival_s"], r["arrival_s"] + r["total_s"]) for r in rows)
        peak = max(sum(1 for s, e in starts if s <= t < e) for t, _ in starts)
        assert peak <= conc
        if conc > 1:
            assert peak > 1


def test_closed_replay_waits_for_file_order_before_releasing_shared_prompts(tmp_path):
    shared = [1, 2, 3, 4, 5]
    calls = [
        {"session_id": sid, "tokenizer": "t", "prompt_token_ids": p, "max_new_tokens": 1}
        for sid, p in [("a", [9]), ("a", shared), ("b", shared)]
    ]
    cfg = ReplayConfig(timing="closed", concurrency=2, block_size=2)
    res = run_replay(write_trace(tmp_path / "order.jsonl", calls), cfg)
    a1, a2, b1 = res.rows
    assert [row["cached_tokens"] for row in res.rows] == [0, 0, 0]
    assert a2["arrival_s"] == b1["arrival_s"] == a1["total_s"]


def test_replay_counts_evicted_rows_but_excludes_the_pending_token(tmp_path):
    calls = [
        {"session_id": str(i), "tokenizer": "t", "arrival_s": 0, "max_new_tokens": 7,
         "prompt_token_ids": [i]}
        for i in range(2)
    ]
    cfg = ReplayConfig(kv_blocks=5, block_size=2)
    res = run_replay(write_trace(tmp_path / "pending.jsonl", calls), cfg)
    # Both have committed four rows. The victim retains its first block only.
    assert [r["recomputed_tokens"] for r in res.rows] == [0, 2]
    assert res.summary["totals"]["recomputed_tokens"] == 2
    assert res.summary["peak_live_blocks"] == 5


def test_tiny_pool_preempts_and_still_finishes(tmp_path):
    recs = [{"session_id": f"s{i}", "tokenizer": "t", "arrival_s": 0.0, "max_new_tokens": 40,
             "prompt_token_ids": list(range(i, i + 30))} for i in range(8)]
    path = write_trace(tmp_path / "p.jsonl", recs)
    res = run_replay(path, ReplayConfig(kv_blocks=12, block_size=8, max_seqs=8))
    assert trace.validate_report_rows(res.rows, block_size=8, simulated=True) == []
    assert res.summary["totals"]["preemptions"] > 0
    assert res.summary["totals"]["recomputed_tokens"] > 0
    assert all(r["output_tokens"] == 40 for r in res.rows)
    assert res.summary["peak_live_blocks"] <= 12


def test_request_larger_than_the_pool_is_an_error_row(tmp_path):
    recs = [
        {"session_id": "a", "tokenizer": "t", "prompt_token_ids": list(range(300)),
         "max_new_tokens": 4},
        {"session_id": "b", "tokenizer": "t", "prompt_token_ids": [1, 2, 3], "max_new_tokens": 4},
    ]
    res = run_replay(write_trace(tmp_path / "e.jsonl", recs), ReplayConfig(kv_blocks=8))
    assert trace.validate_report_rows(res.rows, block_size=BS, simulated=True) == []
    err, ok = res.rows
    assert err["finish_reason"] == "error" and "304 tokens" in err["error"]
    assert err["ttft_s"] is None and err["output_tokens"] == 0
    assert ok["finish_reason"] == "length" and ok["output_tokens"] == 4
    assert res.summary["errors"] == 1
    assert res.summary["totals"]["prompt_tokens"] == 3


def test_cache_blocks_cap_limits_reuse():
    full = run_replay(EXAMPLE, ReplayConfig(kv_blocks=64, timing="closed")).summary
    capped = run_replay(EXAMPLE, ReplayConfig(kv_blocks=64, timing="closed",
                                              cache_blocks=0)).summary
    assert capped["totals"]["cached_tokens"] == 0 < full["totals"]["cached_tokens"]


def check_salt_isolation(monkeypatch):
    build = replay._build_fake
    indexes = []

    def capture_index(cfg, sched_cfg):
        engine, eos = build(cfg, sched_cfg)
        indexes.append(engine.scheduler.index)
        return engine, eos

    monkeypatch.setattr(replay, "_build_fake", capture_index)
    run_replay(EXAMPLE, ReplayConfig(kv_blocks=64, salt="x"))
    (index,) = indexes
    prompt = example_calls()[0].prompt_token_ids
    assert index.lookup(index.root(b"x"), prompt, 1), "replay salt did not populate its namespace"
    assert index.lookup(index.root(b""), prompt, 1) == []
    assert index.lookup(index.root(b"y"), prompt, 1) == []


def test_salt_isolates_namespaces(monkeypatch):
    check_salt_isolation(monkeypatch)


@pytest.mark.mutants
def test_salt_check_detects_dropped_salt(monkeypatch):
    with drop_replay_salt():
        with pytest.raises(AssertionError, match="replay salt"):
            check_salt_isolation(monkeypatch)


def test_bad_config_and_runner(tmp_path):
    with pytest.raises(ValueError):
        run_replay(EXAMPLE, ReplayConfig(evict="random"))
    with pytest.raises(ValueError, match="needs --model"):
        run_replay(EXAMPLE, ReplayConfig(runner="mlx"))
    # the tokenizer check runs before any model is loaded (also without mlx)
    other = tmp_path / "qwen.jsonl"
    smol = "HuggingFaceTB/SmolLM2-135M-Instruct"
    other.write_text(EXAMPLE.read_text().replace(smol, "Qwen/Qwen3-0.6B"))
    with pytest.raises(trace.TraceError, match="does not match model 'smol135'"):
        run_replay(other, ReplayConfig(runner="mlx", model="smol135"))
    with pytest.raises(trace.TraceError, match="not in models.toml"):
        run_replay(EXAMPLE, ReplayConfig(runner="mlx", model=str(tmp_path)))


def test_arrival_timing_needs_arrival_field(tmp_path):
    path = two_turn_trace(tmp_path, forced=False)
    with pytest.raises(trace.TraceError):
        run_replay(path, ReplayConfig(timing="arrival"))
    assert run_replay(path, ReplayConfig()).summary["timing_resolved"] == "closed"


def test_cli_replay_writes_a_valid_report(tmp_path, capsys):
    out, summ = tmp_path / "r.jsonl", tmp_path / "s.json"
    rc = cli.main(["replay", "--trace", str(EXAMPLE), "--runner", "fake", "--kv-blocks", "64",
                   "--block-size", "16", "--evict", "lru", "--out", str(out),
                   "--summary", str(summ), "--salt", "x"])
    assert rc == 0
    assert "12 calls" in capsys.readouterr().out
    assert trace.main(["validate", str(out), "--block-size", "16"]) == 0
    rows = [json.loads(t) for t in out.read_text().splitlines()]
    assert [list(r) for r in rows] == [list(trace.REPORT_KEYS)] * 12
    s = json.loads(summ.read_text())
    for key in ("schema", "config", "model", "tokenizer", "git_sha", "hardware", "calls",
                "totals", "hit_ratio", "evictions", "peak_live_blocks", "wall_s", "ttft_s",
                "provisional"):
        assert key in s, key
    assert s["schema"] == "slipstream.replay/v1" and s["calls"] == 12
    assert s["simulated"] is True and s["provisional"] is True
    assert set(s["ttft_s"]) == {"p50", "p90", "p99"}
    assert s["config"]["kv_blocks"] == 64
    assert s["config"]["salt"] == "x"


def test_cli_all_rejected_writes_reports_and_returns_failure(tmp_path, capsys):
    out, summ = tmp_path / "r.jsonl", tmp_path / "s.json"
    rc = cli.main(["replay", "--trace", str(EXAMPLE), "--kv-blocks", "1",
                   "--out", str(out), "--summary", str(summ)])
    assert rc == 1
    assert "hit ratio n/a" in capsys.readouterr().out
    assert trace.validate_report(out, block_size=BS, simulated=True) == []
    summary = json.loads(summ.read_text())
    assert summary["errors"] == summary["calls"] == 12
    assert summary["hit_ratio"] is None


def test_cli_replay_reports_bad_trace(tmp_path, capsys):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"session_id": "s"}\n')
    rc = cli.main(["replay", "--trace", str(bad), "--out", str(tmp_path / "r.jsonl")])
    assert rc == 1
    assert "missing required key" in capsys.readouterr().err
