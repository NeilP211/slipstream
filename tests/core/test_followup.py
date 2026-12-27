"""bench/followup.py: the walk along the rate grid, the order of the points, the cut and kill rules,
and the registered C1 code on follow-up results. Request records are made up, so no engine runs."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "bench", ROOT / "bench" / "load", ROOT / "bench" / "figures"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import figlib as fl  # noqa: E402
import followup as fu  # noqa: E402
import followup_report as rep  # noqa: E402
import headline as hl  # noqa: E402
import ratesearch as rs  # noqa: E402
import run  # noqa: E402

S = run.SIZES["followup"]
LADDER = S["walk"]["ladder"]
SLIP, MLX = fu.SLIP, fu.MLX


# the design
def test_the_design_is_what_the_document_says():
    full, text = run.SIZES["full"], (ROOT / "docs" / "FOLLOWUP.md").read_text()
    changed = {k for k in full["load"] if full["load"][k] != S["load"][k]}
    assert changed == {"mlx_prompt_cache_size", "search"}
    assert S["load"]["search"] == rs.SearchConfig(levels=(2.0,))
    for k in ("model", "reps", "memory_limit", "b7", "b7m", "tune", "b3i"):
        assert S[k] == full[k]
    assert ", ".join(f"{r:g}" for r in LADDER[:-1]) + "\nand 0.5 req/s" in text
    assert S["walk"]["start"] == {SLIP: 0.3536, MLX: 0.25}
    assert [run.REPORTING_SEED + 4 * r for r in S["walk"]["reps"]] == [14, 18, 22]
    assert (hl.C1_MIN, fu.LEVEL, run.QUIET_MAX_LOAD) == (1.2, 2.0, 2.2)
    cmd = run.server_cmd("mlx_lm.server", run.DEFAULTS["mlx_lm.server"], "m", 1, S["load"])
    assert cmd[-2:] == ["--prompt-cache-size", "0"]


def test_the_ladder_is_the_registered_grid():
    got = set()
    for cut in (0.26, 0.28, 0.31, 0.34, 0.37, 0.4, 0.44, 0.48):
        got |= set(rs.search(lambda r, cut=cut: {"pass": {"2.0": r <= cut}},
                             rs.SearchConfig(levels=(2.0,)))["measured_order"])  # fmt: skip
    assert sorted(got) == LADDER


# the walk
def walked(start, top):
    """Rates in the order they are measured when everything up to `top` passes, and the bracket."""
    passed, order = {}, []
    while True:
        b, r = fu.walk(LADDER, start, passed)
        if r is None:
            return order, (b["r_pass"], b["r_fail"])
        order.append(r)
        passed[r] = r <= top


@pytest.mark.parametrize("start,top,order,bracket", [
    (0.3536, 0.36, [0.3536, 0.3856], (0.3536, 0.3856)),
    (0.3536, 0.42, [0.3536, 0.3856, 0.4205], (0.3856, 0.4205)),
    (0.3536, 0.33, [0.3536, 0.3242], (0.3242, 0.3536)),
    (0.3536, 0.28, [0.3536, 0.3242, 0.2973, 0.2726], (0.2726, 0.2973)),
    (0.3536, 0.1, [0.3536, 0.3242, 0.2973, 0.2726, 0.25], (None, 0.25)),
    (0.25, 0.1, [0.25], (None, 0.25)),
    (0.25, 0.26, [0.25, 0.2726], (0.25, 0.2726)),
    (0.4585, 9, [0.4585, 0.5], (0.5, None)),
])  # fmt: skip
def test_walk(start, top, order, bracket):
    assert walked(start, top) == (order, bracket)


def test_an_end_still_to_be_measured_is_in_the_bracket():
    assert fu.walk(LADDER, 0.25, {}) == ({"r_pass": None, "r_fail": None}, 0.25)
    assert fu.walk(LADDER, 0.25, {0.25: True}) == ({"r_pass": 0.25, "r_fail": 0.2726}, 0.2726)
    down = {"r_pass": 0.3242, "r_fail": 0.3536}
    assert fu.walk(LADDER, 0.3536, {0.3536: False}) == (down, 0.3242)


# a whole pass on made-up records
def recs(passes: bool, full: float = 1.0, n: int = 100) -> list[dict]:
    p99 = 1.5 if passes else 2.5
    return [{"i": i, "ok": i < full * n, "prompt_tokens": 7, "expected_prompt_tokens": 7,
             "output_tokens": 9 if i < full * n else 0, "max_tokens": 9, "tpot_s": 0.02,
             "ttft_s": p99 if i < 5 else 1.0} for i in range(n)]  # fmt: skip


class Pass:
    """Runs the plan with results from a table: the highest rate that passes, per engine."""

    def __init__(self, out: Path, top: dict, twin=(0.4, 0.1), tuned=True, mlx_full=1.0, hours=0.1):
        self.store, self.order, self.hours = fu.FollowupStore(out, "followup"), [], hours
        self.top, self.twin, self.tuned = top, dict(zip(S["b3i"], twin, strict=True)), tuned
        self.mlx_full = mlx_full
        while todo := [p for p in fu.plan(self.store, S) if not self.store.done(p)]:
            self.order.append(todo[0].name)
            self.measure(todo[0])

    def measure(self, p):
        cfg = {"prompt_concurrency": 1}
        result = {}
        if p.bench == "tune":
            result = {"configs": [{"config": cfg, "valid": self.tuned}],
                      "winner": {"config": cfg} if self.tuned else None}  # fmt: skip
        elif p.pid.startswith("search"):
            top = self.twin[p.params["engine"]]
            result = rs.search(lambda r: rs.slo_verdict(recs(r <= top), (2.0,)),
                               S["load"]["search"])  # fmt: skip
        elif p.pid.startswith("confirm"):
            name, rate, rep = (p.params[k] for k in ("cfg", "rate", "rep"))
            full = self.mlx_full if name == MLX else 1.0
            doc = run.rate_doc(rate, 2, recs(rate <= self.top[name], full), 0, rs.LEVELS_S, {})
            run.Store.write_json(run.rate_file(fu.confirm_dir(self.store, name, rep), rate), doc)
        elif p.pid == "verdict":
            result = fu.point_func(p)(p, self.store, S)[0]
        env = {"start": {"time_unix": 0.0}, "end": {"time_unix": self.hours * 3600}}
        self.store.write(p, {"complete": True, "provisional": False, "result": result,
                             "environment": env, "quiet_gate": {"waited_s": 0.0}})  # fmt: skip

    def c1(self) -> dict:
        r = self.store.root
        return hl.c1(r, fl.load_points(r, "b3"), fl.load_points(r, "b3i"))


@pytest.fixture(autouse=True)
def no_summary(monkeypatch):
    """The made-up records have no send or end times, which only the summary reads."""
    import client

    monkeypatch.setattr(client, "summarize", lambda timed: {})


def test_order_of_a_pass_and_an_established_claim(tmp_path):
    p = Pass(tmp_path, {SLIP: 0.36, MLX: 0.1})
    kinds = [n.split("/")[0] for n in p.order]
    assert kinds == ["b7"] * 6 + ["b7m"] * 9 + ["tune"] + ["b3i"] * 2 + ["b3"] * 9 + ["b3", "b3i"]
    walks = [n.split("confirm-")[1] for n in p.order if "confirm" in n]
    first = [f"{SLIP}-0.3536-rep3", f"{MLX}-0.25-rep3", f"{MLX}-0.25-rep4", f"{SLIP}-0.3536-rep4",
             f"{SLIP}-0.3536-rep5", f"{MLX}-0.25-rep5"]  # fmt: skip
    assert walks == first + [f"{SLIP}-0.3856-rep{r}" for r in (3, 4, 5)]
    c = p.c1()
    assert c["interval"] == [0.3536 / 0.25, None] and c["ok"]
    assert c["lines"][2].startswith("C1 verdict: holds")


def test_a_low_slipstream_rate_does_not_hold(tmp_path):
    c = Pass(tmp_path, {SLIP: 0.3, MLX: 0.1}).c1()
    assert c["interval"][0] == pytest.approx(1.189, abs=1e-3) and not c["ok"]
    assert "fails: lower end 1.19" in c["note"]


def test_a_baseline_that_is_faster_gives_an_upper_end(tmp_path):
    c = Pass(tmp_path, {SLIP: 0.33, MLX: 0.38}, twin=(0.33, 0.33)).c1()
    assert c["interval"] == [0.3242 / 0.3856, 0.3536 / 0.3536] and not c["ok"]


def test_a_dead_server_is_invalid_and_gives_no_ratio(tmp_path):
    p = Pass(tmp_path, {SLIP: 0.36, MLX: 0.1}, mlx_full=0.4)
    c = p.c1()
    assert c["interval"] is None and "invalid" in c["note"] and "40% of requests" in c["note"]
    b = p.store.read_id("b3", "verdict")["result"]["sustained"]
    assert b[MLX]["2.0"]["state"] == "invalid" and b[SLIP]["2.0"]["state"] == "confirmed"


def test_without_a_valid_tuning_run_nothing_else_is_measured(tmp_path):
    p = Pass(tmp_path, {SLIP: 0.36, MLX: 0.1}, tuned=False)
    assert p.order[-2:] == ["tune/mlx_lm.server", "b3/verdict"]
    assert "not established" in p.c1()["note"]


def test_a_round_that_does_not_fit_is_not_started(tmp_path):
    # 18 points of 0.45 h before the walks, 6 more in the first round: 8.1 h, then 10.8 h
    p = Pass(tmp_path, {SLIP: 0.26, MLX: 0.1}, hours=0.45)
    assert [n for n in p.order if "confirm" in n][-1] == f"b3/confirm-{SLIP}-0.3242-rep5"
    v = p.store.read_id("b3", "verdict")["result"]
    assert v["walks"] == "cut"
    b = v["sustained"][SLIP]["2.0"]
    assert (b["r_pass"], b["r_fail"], b["state"]) == (0.2973, 0.3242, "search")
    c = p.c1()
    assert c["interval"] is None and "no confirmation runs at 0.297 req/s" in c["note"]


def test_estimate_of_a_round():
    assert fu.estimate_s([0.25, 0.3536], S) == pytest.approx(3 * (2080 + 1470.6 + 120), abs=1)


def test_slipstream_uses_its_registered_tuning(tmp_path):
    store = fu.FollowupStore(tmp_path, "followup")
    assert run.resolve_cfg(store, SLIP) == ("slipstream", {"prefill_tokens": 1024,
                                                           "max_prefill_segments": 4,
                                                           "attn_mode": "kernel"})  # fmt: skip


# running
def test_only_attention_points_wait_for_the_lid():
    b7, tune = run.Point("b7", "x"), run.Point("tune", "y")
    assert fu.pick([b7, tune], closed=lambda: True) == tune
    assert fu.pick([b7, tune], closed=lambda: False) == b7
    assert fu.pick([b7], closed=lambda: True) == b7
    states = iter([True, True, False])
    assert fu.wait_for_lid(b7, closed=lambda: next(states), sleep=lambda s: None) == 60.0
    assert fu.wait_for_lid(tune, closed=lambda: True, sleep=None) == 0.0


def test_status_names_the_next_point_and_ignores_a_stale_pid(tmp_path, monkeypatch, capsys):
    pid = tmp_path / "pid"
    pid.write_text("1")  # alive, but not a runner
    monkeypatch.setattr(fu, "PID_FILE", pid)
    assert fu.main(["--status", "--out", str(tmp_path)]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "runner: not running" and out[-1] == "incomplete: next is b7/float16-rep0"
    assert fu.main(["--stop"]) == 0
    Pass(tmp_path, {SLIP: 0.36, MLX: 0.1})
    assert fu.main(["--status", "--out", str(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "complete"


def test_the_committed_study_is_not_touched_by_the_new_sizes():
    assert json.loads((ROOT / "results/quiet/full/plan.json").read_text())["size"] == "full"
    assert run.SIZES["full"]["load"]["mlx_prompt_cache_size"] is None


# the report
def test_outcome_words():
    c = {"ok": False, "interval": None}
    assert rep.outcome(c) == "not established"
    assert rep.outcome({"ok": True, "interval": [1.3, None]}) == "established"
    assert rep.outcome(c | {"interval": [0.9, 1.1]}) == "refuted"
    assert rep.outcome(c | {"interval": [1.1, 1.3]}) == "not established"  # contains the bar
    assert rep.outcome(c | {"interval": [1.19, None]}) == "not established"  # no upper end


def test_report_of_a_pass(tmp_path):
    p = Pass(tmp_path, {SLIP: 0.36, MLX: 0.1})
    points = fl.all_points(p.store.root)
    for doc in points.values():
        doc["quiet_gate"]["load_at_start"] = 1.5
        doc["environment"] |= {"static": {"git_sha": "abc", "git_dirty": False}}
        doc["environment"]["end"] |= {"lid_closed": False, "loadavg": [1.0, 1.0, 1.0]}
    points["b7/float16-rep1"]["environment"]["end"]["lid_closed"] = True
    c = rep.conditions(points, [(60.0, "Sleep", "Entering Sleep state due to 'Clamshell Sleep'"),
                                (61.0, "Source", "AC"), (90.0, "Wake", "x")])  # fmt: skip
    assert "b7/float16-rep1" in c["lid_closed_points"] and c["lid_closed_s"] == 30
    assert c["display_on_min"] is None and c["sleeps"] == 1 and c["load_at_end_max"] == 1.0
    assert c["power_sources_in_log"] == ["AC"] and c["revisions"] == ["abc"]
    c = rep.conditions(points, [(120.0, "Notification", "Display is turned off")])
    assert c["display_on_min"] == 2.0  # on from the start of the pass
    rows = rep.rates(p.store.root, SLIP, [3, 4, 5])
    got = [(r["rate"], r["passes_2s"], r["p99_ttft_s"], r["runs"], r["over_2s"]) for r in rows]
    assert got == [(0.3536, True, 1.5, 3, 0), (0.3856, False, 2.5, 3, 15)]


def b7(dtype: str, kernel: float) -> dict:
    ratio = {"kernel_over_dense": kernel, "gather_over_dense": 2.0}
    return {"params": {"dtype": dtype},
            "result": {"decode": [{"name": "B8 T1024", "attention_only_ratio_of_medians": ratio}]}}


def test_b7_rows_put_the_registered_ratio_beside_the_open_range():
    now = {f"r{i}": b7("bfloat16", x) for i, x in enumerate((1.4, 1.45, 1.6))}
    kernel, gather = rep.b7_rows({"bfloat16": b7("bfloat16", 1.53)}, now)
    assert kernel["lid_open_median"] == 1.45 and kernel["closed_inside_open_range"]
    assert kernel["above_1.5"] == {"lid_closed": True, "lid_open_median": False}
    assert gather["lid_closed"] == 2.0 and "above_1.5" not in gather
    assert rep.b7_rows({"bfloat16": b7("bfloat16", 1.53)}, {}) == []


def test_b7m_rows():
    def pts(*ms):
        return {str(i): {"result": {"engine": "e", "shapes": {
            "s": {"decode": {"median_ms": x}}, "none": {"decode": None}}}}
            for i, x in enumerate(ms)}  # fmt: skip

    (r,) = rep.b7m_rows(pts(10.0, 11.0, 12.0), pts(12.5, 13.2, 14.0))
    assert r["open_over_closed"] == pytest.approx(1.2) and not r["ranges_overlap"]
    assert rep.b7m_rows(pts(10.0, 11.0, 12.0), pts(9.0, 10.5, 11.0))[0]["ranges_overlap"]


def test_power_events_keeps_only_sleep_display_and_source():
    log = """PM ASL data store: /var/log/powermanagement
2026-12-26 20:00:00 -0500 Assertions  \tSummary- [System: PrevIdle] Using AC(Charge: 100)
2026-12-26 20:01:00 -0500 Assertions  \tPID 1(app) Created X "private name" 00:00:00
2026-12-26 20:02:00 -0500 Notification\tDisplay is turned off
2026-12-26 20:03:00 -0500 Sleep      \tEntering Sleep state due to 'Clamshell Sleep' Using AC (1%)
2026-12-26 20:04:00 -0500 Wake Requests\t[process=x]
2026-12-26 20:05:00 -0500 Wake       \tDarkWake to FullWake Using BATT (Charge:80%)
2026-12-26 23:00:00 -0500 Notification\tDisplay is turned on
"""
    t0 = rep.cond.parse_events("2026-12-26 20:00:00 -0500 a b")[0][0]
    got = [x.split("-0500 ")[1] for x in rep.power_events(log, t0, t0 + 3600)]
    assert got == ["Source AC", "Notification Display is turned off",
                   "Sleep Entering Sleep state due to 'Clamshell Sleep' Using AC (1%)",
                   "Wake DarkWake to FullWake Using BATT (Charge:80%)", "Source BATT"]  # fmt: skip


# the committed pass
RESULTS = ROOT / "results" / "followup"


def test_the_committed_verdicts_are_what_the_committed_records_give():
    store = fu.FollowupStore(ROOT / "results", "followup")
    pts = fu.plan(store, S)
    assert all(store.done(p) for p in pts) and fu.rounds(store, S)[2] == "done"
    for p, fn in ((pts[-2], fu.pt_verdict), (pts[-1], fu.pt_twin_verdict)):
        got, want = json.loads(json.dumps(fn(p, store, S)[0])), store.read(p)["result"]
        for doc in (got, want):  # the B3 verdict was written before the last two points
            doc.pop("spent_s", None)
        assert got == want


def test_the_committed_runs_followed_the_design():
    points = fl.all_points(RESULTS)
    assert not any(p["provisional"] for p in points.values())
    assert all(p["quiet_gate"]["load_at_start"] <= 2.2 for p in points.values())
    runs = [json.loads(f.read_text()) for f in RESULTS.glob("tune/mlx_lm.server/cfg*.json")]
    runs += [p["result"] for n, p in points.items() if n.startswith("b3/confirm-mlx")]
    assert len(runs) == 7 + 3
    assert all(r["launch"]["cmd"][-2:] == ["--prompt-cache-size", "0"] for r in runs)
    for k, seed in ((3, 14), (4, 18), (5, 22)):  # both engines got the same requests
        docs = [d for c in (SLIP, MLX) for d in fl.load_rates(RESULTS, "b3", f"confirm-{c}-rep{k}")]
        assert {d["seed"] for d in docs} == {seed} and all(d["valid"] for d in docs)
        assert len({d["origin"]["workload"]["prompts_sha256"] for d in docs}) == 1


def test_the_committed_summary_is_current():
    doc = json.loads(json.dumps(rep.build(RESULTS)))
    assert doc == json.loads((RESULTS / "summary.json").read_text())
    assert doc["c1"]["outcome"] == "established"
    assert doc["c1"]["registered"]["outcome"] == "not established"
