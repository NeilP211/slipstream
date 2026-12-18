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
`scheduler.commit_spec`.
"""

from __future__ import annotations

import queue
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from slipstream.core.plan import Runner, SpecResult, StepResult
from slipstream.core.scheduler import Event, Request, RequestRejected, Scheduler, Seq
from slipstream.spec import SpecController

ClockKind = Literal["wall", "sim"]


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
    ):
        if clock not in ("wall", "sim"):
            raise ValueError(f"unknown clock {clock!r}")
        if (draft is None) != (scheduler.k == 0):
            raise ValueError("a draft runner and spec_k >= 1 go together")
        self.scheduler = scheduler
        self.runner = runner
        self.spec = SpecController(runner, draft) if draft is not None else None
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
        return not self.inbox.empty() or self.scheduler.has_work()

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
        now = self.now
        events = self._drain(now)
        sched = self.scheduler
        if self.spec is not None:
            return self._finish_step(events + self._spec_step(now))
        plan = sched.plan(now)
        if plan.segments:
            result = self.runner.execute(plan)
            if self.clock == "sim":
                self._sim_now = now + result.t_build_s + result.t_eval_s
        elif sched.waiting and not sched.running:
            raise EngineStall(f"{len(sched.waiting)} requests wait and nothing was planned")
        else:
            result = StepResult({})
        events += sched.commit(plan, result, self.now)
        return self._finish_step(events)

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

    def _finish_step(self, events: list[Event]) -> list[Event]:
        self.steps += 1
        if self.on_event is not None:
            for ev in events:
                self.on_event(ev)
        return events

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
