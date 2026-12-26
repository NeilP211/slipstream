"""Follow-up pass: C1 with a baseline that stays up, and B7 and B7m with the lid open.

    uv run python bench/followup.py --run --quiet
    uv run python bench/followup.py --status
    uv run python bench/followup.py --stop

The design, fixed before any number of this pass existed, is docs/FOLLOWUP.md. The points and their
functions are those of bench/run.py, with these differences:
  - mlx_lm.server runs with --prompt-cache-size 0
  - slipstream uses the configuration of its registered tuning run (results/quiet)
  - B3 has no rate search. Each engine walks along the registered rate grid, and the registered
    confirmation rule judges every rate on its way (`walk`, `rounds`)
  - B7 and B7m points wait until the laptop's lid is open

Results go to `<out>/followup/` in the layout of bench/run.py, so the registered verdict code reads
them. Which rates are run depends on the results, so the list of points grows (`plan`). Finished
points and rates are never run again. `--size rehearsal` runs the same code with tiny numbers; give
it another `--out`.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "bench") not in sys.path:
    sys.path.insert(0, str(ROOT / "bench"))

import env as benv  # noqa: E402
import ratesearch as rs  # noqa: E402
import run  # noqa: E402
from run import Point, Store  # noqa: E402

SLIP, MLX = "slipstream-tuned", "mlx_lm.server-tuned"
LEVEL = rs.HEADLINE_LEVEL_S
PID_FILE = ROOT / ".scratch" / "followup.pid"
NEEDS_LID_OPEN = ("b7", "b7m")
START_S = 60  # per confirmation run: the server's start and the last answers


def _sizes() -> dict[str, dict]:
    full, tiny = copy.deepcopy(run.SIZES["full"]), copy.deepcopy(run.SIZES["smoke"])
    full["load"] |= {"mlx_prompt_cache_size": 0, "search": rs.SearchConfig(levels=(LEVEL,))}
    full |= {"b3": [SLIP, MLX], "b7_reps": 3,
             "walk": {"ladder": [0.25, 0.2726, 0.2973, 0.3242, 0.3536, 0.3856, 0.4205, 0.4585, 0.5],
                      "start": {SLIP: 0.3536, MLX: 0.25}, "reps": [3, 4, 5],
                      "budget_s": 13 * 3600}}  # fmt: skip
    tiny["load"]["search"] = rs.SearchConfig(start=1.0, bisect_steps=1, max_rate=4.0,
                                             levels=(LEVEL,))  # fmt: skip
    tiny["tune"]["mlx_lm.server_stage2"] = [512, 2048]
    tiny |= {"reps": 2, "b3": [SLIP, MLX], "b7_reps": 2,
             "walk": {"ladder": [1.0, 1.414, 2.0, 2.828], "start": {SLIP: 2.0, MLX: 1.0},
                      "reps": [3, 4, 5], "budget_s": 3600}}  # fmt: skip
    return {"followup": full, "rehearsal": tiny}


run.SIZES.update(_sizes())


class FollowupStore(Store):
    """Reads slipstream's tuning from the registered pass: it was valid and is not repeated."""

    def read(self, p: Point) -> dict | None:
        if p.name == "tune/slipstream":
            return Store(ROOT / "results" / "quiet", "full").read(p)
        return super().read(p)


# the walk
def walk(ladder: Sequence[float], start: float,
         passed: Mapping[float, bool]) -> tuple[dict, float | None]:  # fmt: skip
    """(bracket, next rate to measure or None) of a walk from `start` along the ascending `ladder`:
    up while rates pass, down while they fail, until neighbours differ or the ladder ends. An end
    that is still to be measured is in the bracket already, without a verdict."""
    if start not in passed:
        return {"r_pass": None, "r_fail": None}, start
    i, ok, here = ladder.index(start), passed[start], start
    for r in ladder[i + 1 :] if ok else ladder[:i][::-1]:
        if passed.get(r) == ok:
            here = r
            continue
        ends = {"r_pass": here, "r_fail": r} if ok else {"r_pass": r, "r_fail": here}
        return ends, None if r in passed else r
    return {"r_pass": here if ok else None, "r_fail": None if ok else here}, None


def confirm_point(name: str, rate: float, rep: int) -> Point:
    return Point("b3", f"confirm-{name}-{rate:g}-rep{rep}", {"cfg": name, "rate": rate, "rep": rep})


def confirm_dir(store: Store, name: str, rep: int) -> Path:
    """Where the rate files of one repetition are: the folder the registered pass uses."""
    return store.subdir(Point("b3", f"confirm-{name}-rep{rep}"))


def confirmed(store: Store, name: str, rate: float, reps: Sequence[int]) -> dict | None:
    """The confirmation rule on the runs of one rate, None until every run is done."""
    if not all(store.done(confirm_point(name, rate, rep)) for rep in reps):
        return None
    files = [run.rate_file(confirm_dir(store, name, rep), rate) for rep in reps]
    return rs.confirm_rate([json.loads(f.read_text())["records"] for f in files])


def spent_s(store: Store) -> float:
    """Seconds of all finished points, with their waits at the gate."""
    total = 0.0
    for f in store.root.glob("*/*.json"):
        doc = json.loads(f.read_text())
        if not doc.get("complete"):
            continue
        e = doc["environment"]
        total += e["end"]["time_unix"] - e["start"]["time_unix"]
        total += (doc["quiet_gate"] or {}).get("waited_s", 0.0)
    return total


def estimate_s(rates: Sequence[float], S: dict) -> float:
    """Arithmetic length of a round: every rate once per repetition."""
    n = S["load"]["confirm_requests"] + S["load"]["warm"]
    return sum(n / r + START_S for r in rates) * len(S["walk"]["reps"])


def rounds(store: Store, S: dict) -> tuple[list[Point], dict[str, dict], str]:
    """(confirmation points so far in order, {configuration: walk bracket with its confirmation
    results}, state). The state is "open" while a round is unfinished, "cut" when the next round
    does not fit the budget, and "done" when every walk has ended."""
    W = S["walk"]
    pts: list[Point] = []
    seen: dict[str, dict[float, dict]] = {n: {} for n in W["start"]}
    while True:
        at = {n: walk(W["ladder"], r0, {r: rs.passes_at(c, LEVEL) for r, c in seen[n].items()})
              for n, r0 in W["start"].items()}  # fmt: skip
        brackets = {n: rs.sustained(b, seen[n].get(b["r_pass"]), seen[n].get(b["r_fail"]), LEVEL)
                    | {"confirm": {k: seen[n].get(b[k]) for k in ("r_pass", "r_fail")},
                       "rates": {str(r): c for r, c in sorted(seen[n].items())}}
                    for n, (b, _) in at.items()}  # fmt: skip
        todo = {n: r for n, (_, r) in at.items() if r is not None}
        if not todo:
            return pts, brackets, "done"
        new = [confirm_point(n, todo[n], W["reps"][k])
               for k, n in rs.abba(list(todo), len(W["reps"]))]  # fmt: skip
        started = any(store.done(p) for p in new)
        if not started and spent_s(store) + estimate_s(list(todo.values()), S) > W["budget_s"]:
            return pts, brackets, "cut"
        pts += new
        if not all(store.done(p) for p in new):
            return pts, brackets, "open"
        for n, r in todo.items():
            seen[n][r] = confirmed(store, n, r, W["reps"])


def plan(store: Store, S: dict) -> list[Point]:
    """Every point the design asks for, given what is measured so far. The list is final when all
    of its points are done."""
    pts = [Point("b7", f"{dt}-rep{rep}", {"dtype": dt, "rep": rep})
           for rep, dt in rs.abba(S["b7"]["dtypes"], S["b7_reps"])]  # fmt: skip
    pts += [Point("b7m", f"{e}-rep{rep}", {"engine": e, "rep": rep})
            for rep, e in rs.abba(S["b7m"]["engines"], S["reps"])]  # fmt: skip
    pts.append(Point("tune", "mlx_lm.server", {"engine": "mlx_lm.server"}))
    verdicts = [Point("b3", "verdict"), Point("b3i", "verdict")]
    tuned = store.read(pts[-1])
    if tuned is None:
        return pts
    if not rs.tuned_config(tuned["result"])[1]:  # the kill rule: still no working baseline
        return pts + verdicts[:1]
    twin = [Point("b3i", f"search-{e}", {"engine": e}) for e in S["b3i"]]
    pts += twin
    if not all(store.done(p) for p in twin):
        return pts
    walks, _, state = rounds(store, S)
    return pts + walks + ([] if state == "open" else verdicts)


# points
def pt_confirm(p: Point, store: Store, S: dict) -> tuple[dict, dict]:
    """One run of one rate: bench/run.py's confirmation run, with the seed of the repetition."""
    L, model = S["load"], S["model"]
    name, rate, rep = (p.params[k] for k in ("cfg", "rate", "rep"))
    engine, cfg = run.resolve_cfg(store, name)
    seed = run.REPORTING_SEED + 4 * rep
    reqs, wmeta = run.load_requests(model, L["confirm_requests"] + L["warm"], seed, L)
    origin = run.origin(store, engine=engine, config=cfg,
                        mlx_prompt_cache_size=L["mlx_prompt_cache_size"],
                        workload=run.workload_id(reqs, seed, L["warm"], L))  # fmt: skip
    with run.serve(engine, cfg, model, L, f"b3-{p.pid}") as srv:
        measure = run.cached_measure(
            confirm_dir(store, name, rep),
            lambda r: run.http_rate(srv, reqs, r, seed, L["warm"], rs.LEVELS_S, L["timeout"]),
            origin, store.quiet)  # fmt: skip
        verdict = measure(rate)
        mem = srv.memory()
    return {"cfg": name, "rep": rep, "rate": rate, "verdict": verdict, "workload": wmeta,
            "launch": srv.launch}, {
        "model": run.model_meta(model), "engine_config": {"engine": engine, **cfg}, "seed": seed,
        "memory": mem, "weight_dtype": run._wdtype(engine), "pool_dtype": run._pdtype(engine)}


def provisional_inputs(store: Store) -> bool:
    docs = [json.loads(f.read_text()) for b in ("tune", "b3", "b3i")
            for f in (store.root / b).glob("*.json") if f.stem != "verdict"]  # fmt: skip
    return any(d["provisional"] for d in docs)


def pt_verdict(p: Point, store: Store, S: dict) -> tuple[dict, dict]:
    """The brackets of both walks in the layout of bench/run.py's B3 verdict."""
    _, brackets, state = rounds(store, S) if tuned_ok(store) else ([], {}, "not run")
    out = {}
    for name, b in brackets.items():
        docs = (d for rep in S["walk"]["reps"]
                for d in run.rate_docs(confirm_dir(store, name, rep)))  # fmt: skip
        out[name] = {str(LEVEL): run.judged(b, rs.worst_invalid(docs))}
    ratios = run.ratio_table(out, [SLIP], [MLX], ("confirmed",)) if out else {}
    return {"sustained": out, "ratios": ratios, "walks": state, "spent_s": round(spent_s(store))}, {
        "engine_config": {"configs": S["b3"]}, "provisional_inputs": provisional_inputs(store)}


def tuned_ok(store: Store) -> bool:
    return rs.tuned_config(store.read_id("tune", "mlx_lm.server")["result"])[1]


def pt_twin_verdict(p: Point, store: Store, S: dict) -> tuple[dict, dict]:
    """The in-process brackets and their ratio, a search result, as in bench/run.py's B3i."""
    br = {}
    for e in S["b3i"]:
        search = Point("b3i", f"search-{e}")
        invalid = rs.worst_invalid(run.rate_docs(store.subdir(search)))
        br[e] = {lvl: run.judged(b, invalid)
                 for lvl, b in store.read(search)["result"]["brackets"].items()}  # fmt: skip
    ratio = run.ratio_table(br, ["slipstream"], ["mlx_lm"], ("search",))["slipstream / mlx_lm"]
    return {"brackets": br, "search_ratio_slipstream_over_mlx_lm": ratio, "ratio_confirmed": False,
            "configs": {e: run.inproc_cfg(store, e) for e in S["b3i"]}}, {
        "engine_config": {"engines": S["b3i"]}, "provisional_inputs": provisional_inputs(store)}


def point_func(p: Point):
    if p.bench == "b3":
        return pt_verdict if p.pid == "verdict" else pt_confirm
    if p.name == "b3i/verdict":
        return pt_twin_verdict
    return run.point_func(p)


# running
def wait_for_lid(p: Point, closed=benv.lid_closed, sleep=time.sleep, poll_s: float = 30.0) -> float:
    """Seconds waited until the lid is open; at once for points that do not need it."""
    waited = 0.0
    while p.bench in NEEDS_LID_OPEN and closed():
        print(f"lid closed, {p.name} waits for it to open", flush=True)
        sleep(poll_s)
        waited += poll_s
    return waited


def pick(todo: Sequence[Point], closed=benv.lid_closed) -> Point:
    """The next point: the first, or while the lid is closed the first that may run then."""
    if todo[0].bench in NEEDS_LID_OPEN and closed():
        return next((p for p in todo if p.bench not in NEEDS_LID_OPEN), todo[0])
    return todo[0]


def runner_pid() -> int | None:
    """The process id of a running pass, None if there is none."""
    if not PID_FILE.is_file():
        return None
    pid = int(PID_FILE.read_text())
    ps = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True)
    return pid if Path(__file__).name in ps.stdout else None


def run_pass(out: Path, size: str, quiet: bool) -> int:
    if runner_pid() is not None:
        print(f"a pass is already running (pid {runner_pid()})")
        return 1
    PID_FILE.parent.mkdir(exist_ok=True)
    PID_FILE.write_text(str(os.getpid()))
    store, S, tries = FollowupStore(out, size), run.SIZES[size], Counter()
    while todo := [p for p in plan(store, S) if not store.done(p)]:
        p = pick(todo)
        cmd = [sys.executable, __file__, "--point", p.name, "--size", size, "--out", str(out)]
        if quiet:
            lid_s = wait_for_lid(p)
            gate = run.quiet_gate(log=lambda m: print(m, flush=True))
            cmd += ["--quiet-gate", json.dumps({**gate, "waited_s": gate["waited_s"] + lid_s})]
        t = time.perf_counter()
        print(f"{time.strftime('%H:%M:%S')} run  {p.name}", flush=True)
        child = subprocess.Popen(cmd, cwd=ROOT)
        try:
            child.wait()
        finally:
            if child.poll() is None:  # --stop: let the point stop its server first
                child.terminate()
                child.wait()
        tries[p.name] += 1
        ok = store.done(p)
        print(f"{time.strftime('%H:%M:%S')} done {p.name} in {time.perf_counter() - t:.0f} s"
              + ("" if ok else " (FAILED)"), flush=True)  # fmt: skip
        if not ok and tries[p.name] == 2:
            print(f"stopped: {p.name} failed twice")
            return 1
    PID_FILE.unlink()
    return 0 if status(out, size) else 1


def status(out: Path, size: str) -> bool:
    store, S = FollowupStore(out, size), run.SIZES[size]
    pts = plan(store, S)
    todo = [p for p in pts if not store.done(p)]
    pid = runner_pid()
    print(f"runner: {f'running (pid {pid})' if pid else 'not running'}")
    print(f"{len(pts) - len(todo)} of {len(pts)} points done (the walks can add more), "
          f"{spent_s(store) / 3600:.1f} h spent")  # fmt: skip
    if store.done(Point("tune", "mlx_lm.server")) and tuned_ok(store):
        for name, b in rounds(store, S)[1].items():
            done = {r: "pass" if rs.passes_at(c, LEVEL) else "fail" for r, c in b["rates"].items()}
            print(f"{name}: {done or 'no rate judged yet'}")
    print("complete" if not todo else f"incomplete: next is {todo[0].name}")
    return not todo


def stop(timeout_s: float = 120.0) -> int:
    pid = runner_pid()
    if pid is None:
        print("not running")
        return 0
    os.kill(pid, signal.SIGTERM)
    end = time.monotonic() + timeout_s
    while runner_pid() is not None:
        if time.monotonic() > end:
            print(f"pid {pid} is still running after {timeout_s:.0f} s")
            return 1
        time.sleep(0.5)
    print("stopped; --run continues it")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--run", action="store_true", help="run or continue the pass")
    what.add_argument("--status", action="store_true")
    what.add_argument("--stop", action="store_true")
    what.add_argument("--point", help=argparse.SUPPRESS)
    ap.add_argument("--quiet", action="store_true",
                    help=f"wait for load <= {run.QUIET_MAX_LOAD} before every point")  # fmt: skip
    ap.add_argument("--size", choices=["followup", "rehearsal"], default="followup")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--quiet-gate", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.stop:
        return stop()
    if a.status:
        return 0 if status(a.out, a.size) else 1
    # SIGTERM unwinds the stack, so a point stops its server. A shell's `&` leaves SIGINT ignored.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(128 + signal.SIGTERM))
    if a.run:
        return run_pass(a.out, a.size, a.quiet)
    store = FollowupStore(a.out, a.size)
    run.LOG_DIR = ROOT / ".scratch" / f"{a.size}-logs"  # keep the server logs of the quiet passes
    p = next(q for q in plan(store, run.SIZES[a.size]) if q.name == a.point)
    gate = json.loads(a.quiet_gate) if a.quiet_gate else None
    run.execute_point(p, store, a.size, gate, fresh=False, func=point_func(p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
