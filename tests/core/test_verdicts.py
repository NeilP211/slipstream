"""The B3 and B3i verdicts from request records to the printed claim: invalid runs, brackets that
did not survive confirmation, and a missing in-process check never give a rate ratio."""

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "bench", ROOT / "bench" / "load", ROOT / "bench" / "figures"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import headline as hl  # noqa: E402
import ratesearch as rs  # noqa: E402
import run  # noqa: E402

SLIP, MLX = "slipstream-tuned", "mlx_lm.server-tuned"
PAIR = f"{SLIP} / {MLX}"
REPS, N = 3, 200


@pytest.fixture
def S():
    s = copy.deepcopy(run.SIZES["full"])
    s["b3"] = [SLIP, MLX]
    return s


def recs(p99: float, bad: int = 0, prompt_off: int = 0) -> list[dict]:
    """N request records: most at half of `p99`, five at it, the last `bad` without an answer."""
    out = []
    for i in range(N):
        ok = i < N - bad
        out.append({"i": i, "ok": ok, "error": None if ok else "died", "scheduled_s": float(i),
                    "send_s": float(i), "send_lag_s": 0.0, "prompt_tokens": 7 if ok else None,
                    "expected_prompt_tokens": 7 - prompt_off, "output_tokens": 9 if ok else 0,
                    "max_tokens": 9, "ttft_s": (p99 if i < 5 else p99 / 2) if ok else None,
                    "e2e_s": p99 + 1 if ok else None, "tpot_s": 0.02 if ok else None})  # fmt: skip
    return out


def measure(d: Path, name: str, table: dict[float, dict], levels=rs.LEVELS_S):
    """Search one engine whose run at each rate is `recs(**table[rate])`; rates without an entry
    miss every level. Writes the rate files and returns the search result."""
    def m(rate):
        doc = run.rate_doc(rate, 2, recs(**table.get(rate, {"p99": 60.0})), 0, levels, {})
        run.Store.write_json(run.rate_file(d / name, rate), doc)
        return doc["verdict"]

    return rs.search(m)


def results(tmp_path: Path, S: dict, slip: dict, mlx: dict, confirm: dict, inproc=True) -> Path:
    """A finished B3 (and B3i) from the p99 of each engine at each rate. `confirm` overrides
    the confirmation runs: {(engine, rate): recs arguments}, or None for no run at all."""
    store = run.Store(tmp_path, "full")
    for name, table in ((SLIP, slip), (MLX, mlx)):
        res = measure(store.root / "b3", f"search-{name}", table)
        store.write(run.Point("b3", f"search-{name}"),
                    {"complete": True, "provisional": False, "result": res})  # fmt: skip
        ends = res["brackets"]["2.0"]
        for rate in (ends["r_pass"], ends["r_fail"]):
            for rep in range(REPS):
                kw = confirm.get((name, rate), table.get(rate, {"p99": 60.0}))
                if rate is None or kw is None:
                    continue
                doc = run.rate_doc(rate, 2, recs(**kw), 0, rs.LEVELS_S, {})
                f = run.rate_file(store.root / "b3" / f"confirm-{name}-rep{rep}", rate)
                run.Store.write_json(f, doc)
    result, _ = run.pt_b3_verdict(run.Point("b3", "verdict"), store, S)
    store.write(run.Point("b3", "verdict"), {"complete": True, "provisional": False,
                                             "result": result})  # fmt: skip
    if inproc:
        mem = {"footprint_delta_bytes": 2**30, "held_bytes": 1, "needed_bytes": 1}
        for name, table in (("slipstream", slip), ("mlx_lm", mlx)):
            res = measure(store.root / "b3i", f"search-{name}", table)
            store.write(run.Point("b3i", f"search-{name}"),
                        {"complete": True, "provisional": False, "result": res})  # fmt: skip
            store.write(run.Point("b3i", f"memory-{name}"),
                        {"complete": True, "provisional": False, "result": {"memory": mem}})
        result, _ = run.pt_b3i_verdict(run.Point("b3i", "verdict"), store, S)
        store.write(run.Point("b3i", "verdict"), {"complete": True, "provisional": False,
                                                  "result": result})  # fmt: skip
    return tmp_path


def verdict_of(path: Path, bench="b3") -> dict:
    return json.loads((path / "full" / bench / "verdict.json").read_text())["result"]


def c1(path: Path) -> str:
    return next(x for x in hl.report(path) if x.startswith("C1 verdict"))


FAST = {0.25: {"p99": 1.5}, 0.5: {"p99": 1.5}}  # passes 2 s up to 0.5
SLOW = {0.25: {"p99": 1.5}}  # passes 2 s at 0.25, not at 0.2726 or above


def test_a_valid_confirmed_pair_of_brackets_gives_the_ratio(tmp_path, S):
    out = results(tmp_path, S, FAST, SLOW, {})
    v = verdict_of(out)
    assert v["sustained"][SLIP]["2.0"]["state"] == "confirmed"
    lo, hi = v["ratios"][PAIR]["2.0"]
    b = v["sustained"]
    assert lo == b[SLIP]["2.0"]["r_pass"] / b[MLX]["2.0"]["r_fail"] >= 1.2 and hi > lo
    assert c1(out).startswith("C1 verdict: holds")
    assert v["ratios"][PAIR]["4.0"] == [None, None]  # a level that is never confirmed


def test_a_crashed_baseline_is_not_confirmed_and_gives_no_ratio(tmp_path, S):
    dead = {0.25: {"p99": 1.0, "bad": 120}}
    out = results(tmp_path, S, FAST, dead, {})
    v = verdict_of(out)
    b = v["sustained"][MLX]["2.0"]
    assert (b["confirmed"], b["state"]) == (False, "invalid")
    assert "40% of requests came back full length" in b["why"]
    for lvl in ("1.0", "2.0", "4.0"):
        assert v["ratios"][PAIR][lvl] == v["search_ratios"][PAIR][lvl] == [None, None]
    assert verdict_of(out, "b3i")["http_ratio"]["2.0"] == [None, None]
    assert "not established" in c1(out) and "invalid" in c1(out)


def test_a_fail_rate_that_passes_its_confirmation_gives_no_ratio(tmp_path, S):
    out = results(tmp_path, S, FAST, SLOW, {(MLX, 0.2726): {"p99": 1.5}})
    v = verdict_of(out)
    assert v["sustained"][MLX]["2.0"]["r_fail"] == 0.2726
    assert v["sustained"][MLX]["2.0"]["state"] == "unconfirmed"
    assert v["ratios"][PAIR]["2.0"] == [None, None]
    assert v["search_ratios"][PAIR]["2.0"][0] > 1.2  # kept, under a name that says what it is
    assert "not established" in c1(out) and "0.273 req/s passed its confirmation" in c1(out)


def test_a_pass_rate_that_fails_its_confirmation_gives_no_ratio(tmp_path, S):
    out = results(tmp_path, S, FAST, SLOW, {(SLIP, 0.5): {"p99": 2.4}})
    assert verdict_of(out)["ratios"][PAIR]["2.0"] == [None, None]
    assert "failed its confirmation" in c1(out)


def test_c1_needs_the_in_process_check(tmp_path, S):
    out = results(tmp_path, S, FAST, SLOW, {}, inproc=False)
    assert "not established" in c1(out) and "in-process" in c1(out)


def test_c1_needs_confirmation_records(tmp_path, S):
    out = results(tmp_path, S, FAST, SLOW, {})
    f = out / "full" / "b3" / "verdict.json"
    doc = json.loads(f.read_text())
    for cfg in (SLIP, MLX):
        for k in ("confirm", "confirm_pass_rate_passed", "confirm_fail_rate_failed"):
            doc["result"]["sustained"][cfg]["2.0"].pop(k)
    f.write_text(json.dumps(doc))
    assert "not established" in c1(out) and "no confirmation runs" in c1(out)


def test_the_in_process_ratio_is_labelled_as_a_search_result(tmp_path, S):
    v = verdict_of(results(tmp_path, S, FAST, SLOW, {}), "b3i")
    assert v["ratio_confirmed"] is False
    assert v["search_ratio_slipstream_over_mlx_lm"]["2.0"][0] > 1.2


def test_the_in_process_verdict_is_provisional_when_the_http_one_is(tmp_path, S):
    out = results(tmp_path, S, FAST, SLOW, {})
    store, p = run.Store(out, "full"), run.Point("b3i", "verdict")
    assert run.pt_b3i_verdict(p, store, S)[1]["provisional_inputs"] is False
    http = run.Point("b3", "verdict")
    store.write(http, {**store.read(http), "provisional": True})
    assert run.pt_b3i_verdict(p, store, S)[1]["provisional_inputs"] is True


@pytest.mark.parametrize("folder", ["quiet", "provisional"])
def test_committed_verdicts_are_what_the_committed_records_give(folder):
    store = run.Store(ROOT / "results" / folder, "full" if folder == "quiet" else "smoke")
    for bench, fn in (("b3", run.pt_b3_verdict), ("b3i", run.pt_b3i_verdict)):
        p = run.Point(bench, "verdict")
        got, _ = fn(p, store, run.SIZES[store.size])
        assert json.loads(json.dumps(got)) == store.read(p)["result"]


def test_committed_quiet_verdicts_give_no_http_ratio_against_mlx_lm():
    v = verdict_of(ROOT / "results" / "quiet")
    for pair, levels in v["ratios"].items():
        assert all(iv == [None, None] for iv in levels.values()), pair
    assert not any(b["confirmed"] for c in v["sustained"].values() for b in c.values())
