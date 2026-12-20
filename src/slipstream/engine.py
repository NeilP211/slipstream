"""Engine: the step loop that joins a Scheduler to a Runner.

One iteration (`step`): drain the inbox (submits and cancels), `scheduler.plan(now)`,
`runner.execute(plan)` when the plan has rows, `scheduler.commit(plan, result, now)`, and return
the token and finish events. The engine knows nothing about the runner beyond the `Runner`
protocol, so the same loop drives `FakeRunner` (simulation) and the MLX runner.

Clocks: `"wall"` reads `time.perf_counter()` from engine start. `"sim"` is a simulated clock that
advances by each step's reported build plus eval time (for `FakeRunner`, its cost model), and
jumps forward over idle gaps through `wait_until`. Simulated times are never measurements.

The inbox is a `queue.SimpleQueue` of plain Python objects, so other threads may call `submit`
and `cancel`; `step` must run on the one thread that owns the runner.

With a draft runner (and `spec_k >= 1` in the scheduler config) each step is one speculative
iteration: `scheduler.plan_spec`, `SpecController.execute` (draft steps, verify, accept),
`scheduler.commit_spec`. `spec_graph` ("steps", "tail" or "full", see `spec.SpecController`)
fuses part or all of an iteration into one graph when the runner supports it.

Lookahead (`lookahead=True`, no draft): the runner must also offer `launch(plan, prev)` and
`finish(handle)`. A step launches its plan without waiting for it; when the scheduler can plan
the next step before this one is committed (`Scheduler.plan_ahead`: pure decode, nothing
waiting), that step is built and launched too, with its input tokens taken from this step's
unread outputs, and only then are this step's tokens read and committed. The next call to
`step` commits the step already in flight. So the host work of one step (reading tokens,
commit, events, planning, graph building) overlaps the device work of the next. Each call
still commits exactly one step.

Step timing: every step records `plan_s` (inbox and scheduler planning), `build_s` and
`eval_s` (the runner's graph build and its eval plus token read-back), `commit_s` and the whole
`step_s`; `host_s` is `step_s - build_s - eval_s`. `last_timing` holds the latest step and
`timing()` the totals. Under lookahead a step's `build_s` is the build of the step it launched
ahead, and `eval_s` is only the wait for its own tokens.
"""

from __future__ import annotations

import queue
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from slipstream.core.plan import Runner, SpecResult, StepPlan, StepResult
from slipstream.core.scheduler import Event, Request, RequestRejected, Scheduler, Seq
from slipstream.spec import SpecController

ClockKind = Literal["wall", "sim"]
TIMING_KEYS = ("plan_s", "build_s", "eval_s", "commit_s", "host_s", "step_s")


@dataclass(frozen=True, slots=True)
class _Submit:
    req: Request


@dataclass(frozen=True, slots=True)
class _Cancel:
    req_id: int


class EngineStall(RuntimeError):
    """Requests wait, nothing runs, and the scheduler planned nothing: a scheduler bug."""


class Engine:
    def __init__(
        self,
        scheduler: Scheduler,
        runner: Runner,
        clock: ClockKind = "wall",
        on_event: Callable[[Event], None] | None = None,
        draft: Runner | None = None,
        lookahead: bool = False,
        spec_graph: str = "steps",
    ):
        if clock not in ("wall", "sim"):
            raise ValueError(f"unknown clock {clock!r}")
        if (draft is None) != (scheduler.k == 0):
            raise ValueError("a draft runner and spec_k >= 1 go together")
        self.scheduler = scheduler
        self.runner = runner
        self.spec = None
        if draft is not None:
            self.spec = SpecController(runner, draft, graph=spec_graph)
        if lookahead and draft is not None:
            raise ValueError("lookahead covers plain decode steps only, not speculation")
        self.lookahead = lookahead
        self.lookahead_steps = 0  # steps launched before the previous one was committed
        self._inflight: tuple[StepPlan, object] | None = None
        self.last_timing: dict[str, float] | None = None
        self._totals = dict.fromkeys(TIMING_KEYS, 0.0)
        self.clock = clock
        self.on_event = on_event
        self.inbox: queue.SimpleQueue = queue.SimpleQueue()
        self.errors: dict[int, str] = {}  # req_id -> reason the request was rejected
        self.steps = 0
        self._sim_now = 0.0
        self._t0 = time.perf_counter()

    @property
    def peak_live_blocks(self) -> int:
        return self.scheduler.alloc.peak_live_blocks

    # time
    @property
    def now(self) -> float:
        if self.clock == "sim":
            return self._sim_now
        return time.perf_counter() - self._t0

    def wait_until(self, t: float) -> None:
        """Idle until time `t`: the simulated clock jumps, the wall clock sleeps."""
        if self.clock == "sim":
            self._sim_now = max(self._sim_now, t)
        else:
            dt = t - self.now
            if dt > 0:
                time.sleep(dt)

    # requests
    def submit(self, req: Request) -> None:
        self.inbox.put(_Submit(req))

    def cancel(self, req_id: int) -> None:
        self.inbox.put(_Cancel(req_id))

    def seq(self, req_id: int) -> Seq | None:
        return self.scheduler.seqs.get(req_id)

    def has_work(self) -> bool:
        return not self.inbox.empty() or self.scheduler.has_work() or self._inflight is not None

    def _drain(self, now: float) -> list[Event]:
        events = []
        while True:
            try:
                msg = self.inbox.get_nowait()
            except queue.Empty:
                return events
            if isinstance(msg, _Submit):
                try:
                    self.scheduler.submit(msg.req, now)
                except RequestRejected as e:
                    self.errors[msg.req.req_id] = str(e)
                    events.append(Event(msg.req.req_id, None, "error"))
            else:
                self.scheduler.cancel(msg.req_id)

    # loop
    def step(self) -> list[Event]:
        t0 = time.perf_counter()
        now = self.now
        events = self._drain(now)
        sched = self.scheduler
        if self.spec is not None:
            return self._finish_step(events + self._spec_step(now), t0)
        if self.lookahead:
            return self._lookahead_step(events, now, t0)
        plan = sched.plan(now)
        t1 = time.perf_counter()
        if plan.segments:
            result = self.runner.execute(plan)
            if self.clock == "sim":
                self._sim_now = now + result.t_build_s + result.t_eval_s
        elif sched.waiting and not sched.running:
            raise EngineStall(f"{len(sched.waiting)} requests wait and nothing was planned")
        else:
            result = StepResult({})
        t2 = time.perf_counter()
        events += sched.commit(plan, result, self.now)
        return self._finish_step(events, t0, t1 - t0, result, time.perf_counter() - t2)

    def _lookahead_step(self, events: list[Event], now: float, t0: float) -> list[Event]:
        sched, runner = self.scheduler, self.runner
        build = 0.0
        if self._inflight is None:
            plan = sched.plan(now)
            if not plan.segments:
                if sched.waiting and not sched.running:
                    raise EngineStall(f"{len(sched.waiting)} requests wait and nothing was planned")
                t1 = time.perf_counter()
                events += sched.commit(plan, StepResult({}), self.now)
                return self._finish_step(events, t0, t1 - t0, None, time.perf_counter() - t1)
            tb = time.perf_counter()
            handle = runner.launch(plan, None)
            build += time.perf_counter() - tb
        else:
            plan, handle = self._inflight
            self._inflight = None
        tp = time.perf_counter()
        ahead = sched.plan_ahead(plan) if self.inbox.empty() else None
        plan_s = (tp - t0) - build + (time.perf_counter() - tp)
        if ahead is not None:
            tb = time.perf_counter()
            self._inflight = (ahead, runner.launch(ahead, handle))
            build += time.perf_counter() - tb
            self.lookahead_steps += 1
        result = runner.finish(handle)
        if self.clock == "sim":
            self._sim_now = now + result.t_build_s + result.t_eval_s
        t2 = time.perf_counter()
        events += sched.commit(plan, result, self.now)
        commit_s = time.perf_counter() - t2
        timed = StepResult(result.tokens, result.dists, build, result.t_eval_s)
        return self._finish_step(events, t0, plan_s, timed, commit_s)

    def _spec_step(self, now: float) -> list[Event]:
        sched = self.scheduler
        sp = sched.plan_spec(now)
        if not sp.empty:
            res = self.spec.execute(sp)
            if self.clock == "sim":
                self._sim_now = now + res.t_s
        elif sched.waiting and not sched.running:
            raise EngineStall(f"{len(sched.waiting)} requests wait and nothing was planned")
        else:
            res = SpecResult.empty()
        return sched.commit_spec(sp, res, self.now)

    def _finish_step(self, events: list[Event], t0: float, plan_s: float = 0.0,
                     result: StepResult | None = None, commit_s: float = 0.0) -> list[Event]:
        self.steps += 1
        if self.on_event is not None:
            for ev in events:
                self.on_event(ev)
        step_s = time.perf_counter() - t0
        build_s = result.t_build_s if result is not None else 0.0
        eval_s = result.t_eval_s if result is not None else 0.0
        if self.clock == "sim":  # simulated runner times are not measurements of this host
            build_s = eval_s = 0.0
        t = {"plan_s": plan_s, "build_s": build_s, "eval_s": eval_s, "commit_s": commit_s,
             "host_s": step_s - build_s - eval_s, "step_s": step_s}
        self.last_timing = t
        for k, v in t.items():
            self._totals[k] += v
        return events

    def timing(self) -> dict[str, float]:
        """Totals over every step so far, in seconds, plus the step count. Speculative steps
        report only `step_s`, `plan_s` 0 and everything else in `host_s`."""
        return {"steps": self.steps, **self._totals}

    def generate(self, reqs: list[Request]) -> list[Seq]:
        """Submit `reqs`, step until the engine is idle, and return their sequences in order.
        A rejected request has no sequence; its reason is in `errors`."""
        for r in reqs:
            self.submit(r)
        self.run_until_idle()
        return [self.seq(r.req_id) for r in reqs]

    def run_until_idle(self, max_steps: int = 10_000_000) -> list[Event]:
        events: list[Event] = []
        for _ in range(max_steps):
            if not self.has_work():
                return events
            events += self.step()
        raise EngineStall(f"still busy after {max_steps} steps")
