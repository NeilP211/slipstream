"""What one measured rate holds: validity, throughput after the warm-ups, where it came from; and
the tuning outcome read from such files."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "bench", ROOT / "bench" / "load"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import client  # noqa: E402
import ratesearch as rs  # noqa: E402
import run  # noqa: E402


def rec(i: int, prompt=7, **kw) -> dict:
    return {"i": i, "ok": True, "error": None, "scheduled_s": 2.0 * i, "send_s": 2.0 * i,
            "send_lag_s": 0.0, "prompt_tokens": prompt, "expected_prompt_tokens": 7,
            "output_tokens": 10, "max_tokens": 10, "ttft_s": 0.5, "e2e_s": 1.0, "tpot_s": 0.05,
            **kw}  # fmt: skip


def doc(records: list[dict], warm: int = 0) -> dict:
    return run.rate_doc(0.5, 2, records, warm, rs.LEVELS_S, {})


# validity


def test_a_run_whose_prompts_have_another_length_is_not_valid():
    assert doc([rec(i) for i in range(100)])["valid"]
    # one token of difference is allowed, a longer prompt is another workload
    assert doc([rec(i, prompt=8) for i in range(100)])["valid"]
    longer = doc([rec(i, prompt=9 if i < 2 else 7) for i in range(100)])
    assert longer["full_length_fraction"] == 1.0 and not longer["valid"]
    assert rs.invalid_reason(longer) == (0.98, "only 98% of answers report the prompt length that "
                                               "was sent")  # fmt: skip
    assert doc([rec(i, prompt=9 if i < 1 else 7) for i in range(100)])["valid"]


def test_an_answer_without_a_prompt_count_does_not_count_as_the_same_prompt():
    assert not doc([rec(i, prompt=None) for i in range(100)])["valid"]


def test_a_crashed_run_is_reported_as_incomplete_not_as_a_prompt_mismatch():
    dead = [rec(i, ok=False, prompt=None, output_tokens=0, error="x", ttft_s=None, tpot_s=None)
            for i in range(60)]  # fmt: skip
    d = doc([rec(i) for i in range(40)] + dead)
    assert not d["valid"]
    assert rs.invalid_reason(d) == (0.4, "only 40% of requests came back full length")


# throughput


def test_throughput_starts_at_the_first_timed_request():
    d = doc([rec(i) for i in range(30)], warm=10)
    s = d["summary"]
    # requests 10 to 29 are sent from second 20 to second 58; the last ends at 59
    assert s["duration_s"] == pytest.approx(39.0)
    assert s["request_throughput"] == pytest.approx(20 / 39)
    assert s["output_token_throughput"] == pytest.approx(200 / 39)
    assert s["offered_rate"] == pytest.approx(0.5)
    assert client.summarize([rec(i) for i in range(30)])["duration_s"] == pytest.approx(59.0)


def test_in_process_records_end_where_their_last_token_did():
    late = rec(1, send_s=3.0, send_lag_s=1.0, e2e_s=4.0, end_s=6.0)  # e2e counts from the schedule
    assert client.summarize([rec(0), late])["duration_s"] == pytest.approx(6.0)


# where a measurement came from


def test_a_cached_rate_is_reused_only_under_the_same_conditions(tmp_path):
    f, calls = tmp_path / "rate-1.json", []

    def measure():
        calls.append(1)
        return {"verdict": {"x": len(calls)}}

    noisy = {"quiet": False, "git_sha": "a", "config": {"np": 4}, "levels": (1.0, 2.0)}
    first = run.cached_doc(f, noisy, measure)
    assert run.cached_doc(f, noisy, measure) == first and len(calls) == 1
    for key, value in (("quiet", True), ("git_sha", "b"), ("config", {"np": 8})):
        with pytest.raises(run.StaleMeasurement, match=key):
            run.cached_doc(f, {**noisy, key: value}, measure)
    assert len(calls) == 1 and json.loads(f.read_text()) == first  # refused, not overwritten


def test_a_cached_rate_without_an_origin_is_refused(tmp_path):
    f = tmp_path / "rate-1.json"
    f.write_text(json.dumps({"verdict": {}}))
    with pytest.raises(run.StaleMeasurement):
        run.cached_doc(f, {"quiet": True}, dict)


def test_a_quiet_resume_refuses_the_rates_of_a_noisy_start(tmp_path):
    from test_rate_search import QueueEngine

    eng, store, d = QueueEngine(5.3), run.Store(tmp_path, "full"), tmp_path / "search-x"

    def search(quiet, stop_after=99):
        store.quiet, n = quiet, []

        def measure(rate):
            if len(n) == stop_after:
                raise KeyboardInterrupt
            n.append(rate)
            return {"verdict": eng.measure(rate)}

        return rs.search(run.cached_measure(d, measure, run.origin(store, seed=2)))

    with pytest.raises(KeyboardInterrupt):
        search(None, stop_after=3)
    with pytest.raises(run.StaleMeasurement, match="quiet"):
        search({"load_at_start": 1.0})
    assert search(None)["brackets"]  # the same conditions still resume


def test_a_verdict_over_provisional_inputs_stays_provisional():
    quiet = {"load_at_start": 1.0}
    p = run.Point("b3", "verdict")
    args = (p, "full", quiet, run.benv.snapshot(), {})
    assert run.point_doc(*args, {})["provisional"] is False
    assert run.point_doc(*args, {"provisional_inputs": True})["provisional"] is True


def test_a_recorded_command_is_relative_to_the_checkout(monkeypatch):
    monkeypatch.setattr(run.sys, "argv", [str(ROOT / "bench/run.py"), "--out", f"{ROOT}/results"])
    doc = run.point_doc(run.Point("b3", "verdict"), "full", None, run.benv.snapshot(), {}, {})
    assert doc["command"] == "uv run python bench/run.py --out ./results"


# tuning


def cfg(k, p99, tpot, valid=True):
    return {"config": {"k": k}, "valid": valid,
            "verdict": {"p99_ttft_s": p99, "mean_tpot_s": tpot}}  # fmt: skip


def test_tuning_winner_is_the_valid_run_with_the_lowest_p99_that_meets_the_token_rate():
    res = [cfg(0, 0.5, 0.2), cfg(1, 0.9, 0.05), cfg(2, 0.7, 0.06), cfg(3, None, 0.01, False),
           cfg(4, 0.1, 0.01, False)]  # fmt: skip
    assert run.pick_winner(res)["config"] == {"k": 2}


def test_tuning_without_a_valid_run_has_no_winner():
    res = [cfg(0, None, 0.05, False), cfg(1, 0.4, 0.05, False), cfg(2, 3.0, 0.5)]
    assert run.pick_winner(res) is None
    out = {"configs": [{**r, **r["verdict"]} for r in res], "winner": None}
    assert rs.tuned_config(out) == ({"k": 0}, False)


def test_a_stored_winner_that_was_not_valid_counts_as_no_winner():
    """The committed tuning file of mlx_lm.server names a winner although all 7 runs failed."""
    r = json.loads((ROOT / "results/quiet/full/tune/mlx_lm.server.json").read_text())["result"]
    assert not any(c["valid"] for c in r["configs"])
    assert rs.tuned_config(r) == ({"prompt_concurrency": 1, "decode_concurrency": 8,
                                   "prefill_step_size": 2048}, False)  # fmt: skip
    r = json.loads((ROOT / "results/quiet/full/tune/slipstream.json").read_text())["result"]
    assert rs.tuned_config(r) == (r["winner"]["config"], True)


@pytest.mark.parametrize("dies", [False, True])
def test_a_tuning_point_names_its_weights_its_rate_and_whether_it_found_a_winner(
        tmp_path, monkeypatch, dies):  # fmt: skip
    """llama-server's default passes 2 s only up to 0.5, or dies in every run."""
    srv = SimpleNamespace(memory=lambda: {"max_process_bytes": 1}, launch={})

    def measure(srv, reqs, rate, seed, warm, levels, timeout):
        good = {"ttft_s": 1.0 if rate <= 0.5 else 9.0}
        dead = {"ok": False, "output_tokens": 0, "ttft_s": None, "tpot_s": None}
        records = [rec(i, **(dead if dies and i else good)) for i in range(50)]
        return run.rate_doc(rate, seed, records, 0, levels, {})

    monkeypatch.setattr(run, "load_requests",
                        lambda *a: ([{"prompt": "a", "max_tokens": 10}], {}))  # fmt: skip
    monkeypatch.setattr(run, "serve", lambda *a: nullcontext(srv))
    monkeypatch.setattr(run, "http_rate", measure)
    monkeypatch.setattr(run, "model_meta", lambda model: {})
    p = run.Point("tune", "llama-server", {"engine": "llama-server"})
    result, meta = run.pt_tune(p, run.Store(tmp_path, "full"), run.SIZES["full"])
    assert meta["weight_dtype"].startswith("f16")
    assert result["rate"] == (0.25 if dies else 0.5)
    assert bool(result["rate_note"]) == bool(result["winner_note"]) == dies
    assert (result["winner"] is None) == dies


# the prompts of B1


class WordTok:
    """A tokenizer whose tokens are words."""

    def decode(self, ids):
        return " ".join(f"w{i}" for i in ids)

    def encode(self, text, add_special_tokens=False):
        return [int(w[1:]) for w in text.split()]


def test_every_b1_engine_gets_the_same_prompts():
    S = run.SIZES["full"]
    ids = list(range(80_000))
    for variant in ("uniform", "mixed"):
        for B in S["b1"]["batches"]:
            tokens = run.b1_prompts(ids, run.b1_lens(B, variant, S))
            reqs = run.b1_text(WordTok(), tokens, 128)
            assert [WordTok().encode(r["prompt"]) for r in reqs] == tokens
            assert [r["prompt_tokens"] for r in reqs] == run.b1_lens(B, variant, S)
    a, b = run.b1_prompts(ids, [4, 4]), run.b1_prompts(ids, [4, 5])
    assert run.prompts_sha256(a) == run.prompts_sha256([list(p) for p in a])
    assert run.prompts_sha256(a) != run.prompts_sha256(b)


def test_b1_refuses_a_prompt_that_text_cannot_carry():
    class Lossy(WordTok):
        def decode(self, ids):
            return super().decode(ids[:-1])

    with pytest.raises(ValueError, match="text"):
        run.b1_text(Lossy(), [[1, 2, 3]], 8)
