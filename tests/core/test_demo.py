"""The demo page: the recorder on the toy model, and the page's numbers against the results."""

import json
import sys
from pathlib import Path

import pytest

from slipstream.core.fake import FakeRunner, ToyLM
from slipstream.core.scheduler import Request, Scheduler, SchedulerConfig
from slipstream.engine import Engine

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "demo"))
import build  # noqa: E402
import record as rec  # noqa: E402

BS, POOL = 4, 24
STEM = [3, 1, 4, 1, 5, 9, 2, 6, 5]


def replay(recording: dict) -> list[list]:
    """The state of every block after every step, rebuilt from the changes alone."""
    state = [rec.FREE] * recording["pool_blocks"]
    out = []
    for step in recording["steps"]:
        for b, s in step.get("blocks", {}).items():
            state[int(b)] = s
        out.append(list(state))
    return out


@pytest.fixture
def run():
    """A toy run with a shared stem, a request that waits for another, and evictions."""
    sched = Scheduler(SchedulerConfig(num_blocks=POOL, block_size=BS, prefill_tokens_per_step=8,
                                      prefill_tokens_idle=8))  # fmt: skip
    engine = Engine(sched, FakeRunner(POOL, BS, ToyLM()), clock="sim")
    truth = []
    commit = sched.commit

    def spy(*a, **k):
        events = commit(*a, **k)
        sched.alloc.check(sched.live_tables())
        truth.append(rec.block_states(sched))
        return events

    sched.commit = spy
    arrivals = [
        rec.Arrival(0, 0, lambda: Request(0, STEM + [7], 20, ignore_eos=True)),
        rec.Arrival(1, 5, lambda: Request(1, STEM + [8], 24, ignore_eos=True)),
        rec.Arrival(2, 2, lambda: Request(2, STEM + [7] + list(engine.seq(0).generated), 30,
                                          ignore_eos=True), after=0),
        rec.Arrival(3, 0, lambda: Request(3, [11] * 21, 30, ignore_eos=True), after=1),
    ]  # fmt: skip
    return engine, rec.record(engine, arrivals, lambda r, t: f"{t} "), truth


def test_changes_rebuild_every_step(run):
    _, recording, truth = run
    assert replay(json.loads(json.dumps(recording))) == truth


def test_recording_covers_sharing_reuse_and_eviction(run):
    _, recording, truth = run
    assert any(isinstance(s, list) and len(s) > 1 for state in truth for s in state)
    assert any(s == rec.KEPT for state in truth for s in state)
    assert sum(s.get("evicted", 0) for s in recording["steps"]) > 0
    cached = {r["req_id"]: r["cached_tokens"] for r in recording["requests"]}
    assert cached[0] == 0 and cached[1] == 8 and cached[2] > 8


def test_recorded_tokens_and_life_cycle(run):
    engine, recording, _ = run
    for r in recording["requests"]:
        i = r["req_id"]
        text = "".join(t for s in recording["steps"] for q, t in s.get("tokens", []) if q == i)
        assert text.split() == [str(t) for t in engine.seq(i).generated]
        at = {k: [n for n, s in enumerate(recording["steps"])
                  if i in [x[0] if isinstance(x, list) else x for x in s.get(k, [])]]
              for k in ("arrived", "admitted", "tokens", "finished")}  # fmt: skip
        assert len(at["arrived"]) == len(at["admitted"]) == len(at["finished"]) == 1
        assert at["arrived"] <= at["admitted"] <= at["tokens"][:1]
        assert at["tokens"][-1] == at["finished"][0]


def test_written_blocks_belong_to_a_request_that_ran(run):
    _, recording, truth = run
    for n, s in enumerate(recording["steps"]):
        done = set(s.get("finished", []))
        for b in s.get("written", []):
            assert isinstance(truth[n][b], list) or done


# The page


@pytest.fixture(scope="module")
def page() -> str:
    return build.PAGE.read_text()


def test_committed_page_matches_its_sources_and_the_readme():
    assert build.check() == []


def test_page_shows_both_outcomes_of_the_rate_comparison(page):
    c1 = json.loads((ROOT / build.FOLLOWUP).read_text())["c1"]
    panel = page[page.index('<section class="wide"'):]
    panel = " ".join(build.re.sub(r"<[^>]+>", " ", panel[:panel.index("</section>")]).split())
    registered = panel.index(f"{c1['registered']['outcome'].capitalize()}")
    assert registered < panel.index(f"{c1['outcome'].capitalize()}, narrowly")
    assert "--prompt-cache-size 0" in panel


def test_page_shows_the_headline_numbers_of_the_results(page):
    memory = json.loads((ROOT / build.VERDICT).read_text())["result"]["memory"]
    shown = {m[1]: m[3] for m in build.MARKED.findall(page) if m[2] == "mib"}
    assert shown == {f"result.memory.{e}.footprint_delta_bytes":
                     f"{memory[e]['footprint_delta_bytes'] / 2**20:.0f}"
                     for e in ("slipstream", "mlx_lm")}  # fmt: skip


@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        ('data-fmt="mib">2113<', 'data-fmt="mib">2013<', "page says '2013'"),
        ('"tok_s":128.', '"tok_s":138.', "race mixed 8 slipstream-kernel"),
        ('"wall_s":7.9', '"wall_s":6.9', "race mixed 8 slipstream-kernel"),
        ('"note":"over the memory budget"', '"note":""', "race mixed 1 mlx_lm"),
        ('"cached_tokens":80', '"cached_tokens":96', "embedded recording"),
        ('data-fmt="s3">1.998<', 'data-fmt="s3">1.979<', "page says '1.979'"),
        ('data-fmt="int">1500<', 'data-fmt="int">500<', "page says '500'"),
        ("<h2>Race</h2>", "<h2>Race, 2.5x faster</h2>", "number without a source"),
        ("With equal lengths", "At 32 requests", "number without a source"),
        ("`step ${", "`step 7 ${", "number typed into a script string"),
        ("</footer>", '<img src="https://example.com/a.png"></footer>', "outside reference"),
        ("</footer>", f"a {chr(0x2014)} b</footer>", "banned dash"),
    ],
)
def test_check_catches_a_changed_page(page, old, new, problem):
    assert build.check_page(page) == []
    assert old in page
    bad = build.check_page(page.replace(old, new, 1))
    assert any(problem in b for b in bad), bad


def test_sentences_about_the_race_are_checked_against_the_data():
    races = build.races(ROOT)
    build.check_verdicts(ROOT, races)
    for shape, batch, engine in [("uniform", 8, build.MLX), ("mixed", 2, build.MLX)]:
        changed = json.loads(json.dumps(races))
        race = next(r for r in changed if (r["shape"], r["batch"]) == (shape, batch))
        lane = next(x for x in race["lanes"] if x["engine"] == engine)
        lane["tok_s"] = 1.0 if shape == "uniform" else 1e6
        with pytest.raises(build.Problem):
            build.check_verdicts(ROOT, changed)


@pytest.mark.parametrize(
    "change",
    [
        lambda c1, us, mlx: c1.update(outcome="refuted"),
        lambda c1, us, mlx: c1["registered"].update(outcome="established"),
        lambda c1, us, mlx: us.update(over_2s=5),
        lambda c1, us, mlx: us.update(passes_2s=False),
        lambda c1, us, mlx: mlx.update(passes_2s=True),
        lambda c1, us, mlx: us.update(rate=0.3536),
    ],
)
def test_sentences_about_the_rate_are_checked_against_the_data(change):
    c1 = json.loads((ROOT / build.FOLLOWUP).read_text())["c1"]
    build.check_rate_sentences(ROOT, c1)
    rates = c1["rates"]
    change(c1, rates["slipstream-tuned"][1], rates["mlx_lm.server-tuned"][0])
    with pytest.raises(build.Problem):
        build.check_rate_sentences(ROOT, c1)


def test_lanes_say_what_is_not_comparable():
    for r in build.races(ROOT):
        note = {x["engine"]: x["note"] for x in r["lanes"]}
        assert note[build.LLAMA] == "other prompts, over HTTP"
        assert note[build.MLX] == ("over the memory budget" if r["shape"] == "mixed" else "")
        assert note[build.US] == ""
    assert all("not like for like" in v for v in build.VERDICTS.values())


def test_recording_is_a_whole_run_of_the_real_engine():
    recording = json.loads(build.RECORDING.read_text())
    states = replay(recording)
    assert all(len(s) == recording["pool_blocks"] for s in states)
    assert not any(isinstance(b, list) for b in states[-1])  # everything finished
    for r in recording["requests"]:
        tokens = sum(q == r["req_id"] for s in recording["steps"] for q, _ in s.get("tokens", []))
        assert tokens == r["output_tokens"]
        assert r["cached_tokens"] % recording["block_size"] == 0
