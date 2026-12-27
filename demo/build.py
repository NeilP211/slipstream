"""Build demo/index.html from the committed results and the recorded run, or check it.

    uv run python demo/build.py            write demo/index.html
    uv run python demo/build.py --check    exit 1 if a number on the page is not from its source

The page is one file with no outside requests. Its numbers come from committed files:
`results/quiet` (memory, throughput, conditions, the registered request rate), `results/followup`
(the request rate of the follow-up) and `demo/recording.json` (block and token counts of the
chats, written by demo/record.py). Numbers in the page text are written as
`<span data-src="FILE#PATH" data-fmt="FMT">`; the race numbers are in the embedded JSON, each
lane with the result file it came from.

`--check` reads the committed page again and fails when
- a rebuild from the sources gives a different page;
- a marked number, or a race lane, differs from the value in its source file;
- the page text or a string in the script has a number that is not marked;
- the page loads anything from outside;
- the README does not open with the hook the page shows.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import statistics
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "figures"))
import headline as hl  # noqa: E402
from numbers_in_text import extract_numbers  # noqa: E402

TEMPLATE = ROOT / "demo" / "template.html"
RECORDING = ROOT / "demo" / "recording.json"
PAGE = ROOT / "demo" / "index.html"
README = ROOT / "README.md"
BRAND = ROOT / "docs" / "brand"
RESULTS = "results/quiet/full"

US, MLX, LLAMA = "slipstream-kernel", "mlx_lm", "llama-server"
LABELS = {US: "slipstream", MLX: "mlx-lm", LLAMA: "llama.cpp (f16)"}
SHAPES = {"mixed": "Mixed lengths", "uniform": "Equal lengths"}
START_BATCH = 8
LIKE_FOR_LIKE = {US, MLX}  # the same prompts, in process; see NOT_ALIKE for the third
NOT_ALIKE = ("The llama.cpp lane is not like for like: its prompts have the same lengths but other "
             "text, and it ran as an HTTP server.")
VERDICTS = {
    "mixed": "With mixed lengths slipstream beats mlx-lm as soon as requests share a batch. mlx-lm "
             "went over the benchmark's memory budget and grew swap in these runs, so it may do "
             "better with more memory. " + NOT_ALIKE,
    "uniform": "With equal lengths slipstream is slower than mlx-lm at every batch size. "
               + NOT_ALIKE,
}  # fmt: skip

HOOK = (
    "An LLM inference engine written from scratch for the Mac. It served the same requests in "
    "{mem_slipstream} MiB of working memory where mlx-lm needed {mem_mlx} MiB."
)

VERDICT = f"{RESULTS}/b3i/verdict.json"
B1 = f"{RESULTS}/b1/{US}-mixed-rep0.json"
MEM = "result.memory.{}.footprint_delta_bytes"
FOLLOWUP = "results/followup/summary.json"
LEVEL = hl.rs.HEADLINE_LEVEL_S
# the registered rates of slipstream at the 2 s level; "/" because one of the keys is "2.0"
RATE = (f"{RESULTS}/b3/verdict.json", f"result/sustained/{hl.SLIP}/{LEVEL}/")
OURS, BASE = f"c1/rates/{hl.SLIP}/1/", f"c1/rates/{hl.MLX}/0/"  # see check_rate_sentences
BASE_RUN = f"results/followup/b3/confirm-{hl.MLX}-0.25-rep3.json"
SLOTS = {
    "mem_slipstream": (VERDICT, MEM.format("slipstream"), "mib"),
    "mem_mlx": (VERDICT, MEM.format("mlx_lm"), "mib"),
    "mem_requests": (f"{RESULTS}/b3i/memory-mlx_lm.json", "result.run.verdict.requests", "int"),
    # the first timed request is number 20, after requests 0 to 19
    "mem_warmups": (f"{RESULTS}/b3i/memory-mlx_lm.json", "result.run.records.0.i", "int"),
    "block_tokens": ("demo/recording.json", "block_size", "int"),
    "chip": (B1, "environment.static.chip", "text"),
    "ram": (B1, "environment.static.ram_bytes", "gib"),
    "model": (B1, "model.repo", "name"),
    "level": (RATE[0], RATE[1] + "level_s", "g"),
    "reg_rate": (RATE[0], RATE[1] + "r_pass", "s3"),
    "reg_p99": (RATE[0], RATE[1] + "confirm/r_pass/pooled/p99_ttft_s", "s2"),
    "fu_rate": (FOLLOWUP, OURS + "rate", "s3"),
    "fu_p99": (FOLLOWUP, OURS + "p99_ttft_s", "s3"),
    "fu_over": (FOLLOWUP, OURS + "over_2s", "int"),
    "fu_requests": (FOLLOWUP, OURS + "requests", "int"),
    "fu_base_rate": (FOLLOWUP, BASE + "rate", "s3"),
    "fu_base_p99": (FOLLOWUP, BASE + "p99_ttft_s", "s2"),
    "fu_ratio": (FOLLOWUP, "c1/ratio_interval/0", "s2"),
    "fu_flag": (BASE_RUN, "result/launch/cmd/-2", "text"),
    "fu_flag_value": (BASE_RUN, "result/launch/cmd/-1", "text"),
}
FORMATS = {
    "mib": lambda v: f"{v / 2**20:.0f}",
    "gib": lambda v: f"{v / 2**30:.0f}",
    "int": lambda v: f"{v:d}",
    "g": lambda v: f"{v:g}",
    "s2": lambda v: f"{v:.2f}",
    "s3": lambda v: f"{v:.3f}",
    "text": str,
    "name": lambda v: v.split("/")[-1],
}


class Problem(Exception):
    pass


def lookup(root: Path, file: str, path: str):
    obj = json.loads((root / file).read_text())
    for key in path.split("/" if "/" in path else "."):
        obj = obj[int(key) if isinstance(obj, list) else key]
    return obj


def slot(root: Path, name: str) -> str:
    file, path, fmt = SLOTS[name]
    text = html.escape(FORMATS[fmt](lookup(root, file, path)))
    return f'<span data-src="{file}#{path}" data-fmt="{fmt}">{text}</span>'


def b1_runs(root: Path, engine: str, shape: str) -> list[tuple[str, dict]]:
    """(file, point) of every repetition of one engine and prompt shape in B1."""
    files = sorted((root / RESULTS / "b1").glob(f"{engine}-{shape}-rep*.json"))
    return [(str(f.relative_to(root)), json.loads(f.read_text())) for f in files]


def lane_note(engine: str, points: list[dict]) -> str:
    """What a reader has to know next to the number of a lane."""
    if engine not in LIKE_FOR_LIKE:
        return "other prompts, over HTTP"
    over = [p["memory"]["under_limit"] is False for p in points]
    if any(over) != all(over):
        raise Problem(f"only some runs of {engine} went over the memory limit")
    return "over the memory budget" if over[0] else ""


def races(root: Path) -> list[dict]:
    """One race per shape and batch size: for each engine the run with the median speed."""
    runs = {(e, s): b1_runs(root, e, s) for e in LABELS for s in SHAPES}
    if len({len(r) for r in runs.values()}) != 1 or len(runs[US, "mixed"]) % 2 == 0:
        raise Problem("the engines need the same odd number of B1 repetitions")
    out = []
    for shape in SHAPES:
        for b in sorted(runs[US, shape][0][1]["result"]["batches"], key=int):
            lanes, prompts = [], set()
            for engine, label in LABELS.items():
                rows = [(p["result"]["batches"][b], f) for f, p in runs[engine, shape]]
                rows.sort(key=lambda r: r[0]["output_tokens_per_s"])
                row, file = rows[len(rows) // 2]
                prompts.add((*sorted(row["lens"]), row["output_tokens"]))
                lanes.append({"engine": engine, "label": label, "src": file,
                              "tok_s": row["output_tokens_per_s"], "wall_s": row["wall_s"],
                              "note": lane_note(engine, [p for _, p in runs[engine, shape]])})
            if len(prompts) != 1:
                raise Problem(f"{shape} {b}: the prompt lengths or output counts differ")
            *lens, tokens = prompts.pop()
            if len(lens) > 1 and len(set(lens[:-1])) != 1:
                raise Problem(f"{shape} {b}: more than one short length")
            out.append({"shape": shape, "batch": int(b), "longest": lens[-1],
                        "shortest": lens[0], "output_tokens": tokens, "lanes": lanes})
    return out  # fmt: skip


def check_verdicts(root: Path, all_races: list[dict]) -> None:
    """The sentences of VERDICTS, as conditions on the data."""
    for r in all_races:
        speed = {x["engine"]: x["tok_s"] for x in r["lanes"]}
        where = f"{r['shape']} batch {r['batch']}"
        if r["shape"] == "uniform" and not speed[US] < speed[MLX]:
            raise Problem(f"slipstream is not slower than mlx-lm at {where}")
        if r["shape"] == "mixed" and r["batch"] > 1 and not speed[MLX] < speed[US]:
            raise Problem(f"slipstream does not beat mlx-lm at {where}")
    mixed = [p for _, p in b1_runs(root, MLX, "mixed")]
    if not all(p["environment"]["swap_growth_mb"] > 0 for p in mixed):
        raise Problem("a mixed mlx-lm run did not grow swap")
    if any(p["memory"]["under_limit"] for p in mixed):
        raise Problem("a mixed mlx-lm run stayed under the memory limit")
    sent = {p["result"].get("client") for _, p in b1_runs(root, LLAMA, "mixed")}
    if not all("over HTTP" in (s or "") for s in sent):
        raise Problem("the page says llama.cpp ran as an HTTP server")
    if not lookup(root, VERDICT, "result.footprint_ratio_mlx_lm_over_slipstream") < 2:
        raise Problem("the page says the memory goal was missed")


def check_rate_sentences(root: Path, c1: dict) -> None:
    """The words of the request rate panel, as conditions on the data. `c1` is the follow-up's."""
    if (c1["registered"]["outcome"], c1["outcome"]) != ("not established", "established"):
        raise Problem("the panel says not established, then established in the follow-up")
    if f"{hl.MLX} invalid" not in c1["registered"]["note"]:
        raise Problem("the panel says mlx_lm.server failed in every registered run")
    file, path = RATE
    registered = lookup(root, file, path + "r_pass")
    if lookup(root, file, path + "confirm/r_pass/pass/" + str(LEVEL)):
        raise Problem("the panel says slipstream's registered rate did not hold")
    ours, base = c1["rates"][hl.SLIP][1], c1["rates"][hl.MLX][0]
    if not ours["passes_2s"] or base["passes_2s"] or ours["rate"] != registered:
        raise Problem("the panel says slipstream passed at its registered rate and mlx_lm.server "
                      "failed")
    n, over = ours["requests"], ours["over_2s"]
    p99 = [hl.rs.percentile([0.0] * (n - k) + [LEVEL + 1] * k, 99) for k in (over, over + 1)]
    if not p99[0] <= LEVEL < p99[1]:
        raise Problem("the panel says one more slow request would have failed the rate")


def hook(root: Path, mark: bool) -> str:
    names = ("mem_slipstream", "mem_mlx")
    vals = {n: slot(root, n) for n in names}
    if mark:
        return HOOK.format(**{n: f"<b>{v}</b>" for n, v in vals.items()})
    return HOOK.format(**{n: re.sub(r"<[^>]+>", "", v) for n, v in vals.items()})


def build(root: Path = ROOT) -> str:
    recording = json.loads(RECORDING.read_text())
    if recording["model"] != lookup(root, B1, "model.name"):
        raise Problem("the recording and the benchmark used different models")
    all_races = races(root)
    check_verdicts(root, all_races)
    check_rate_sentences(root, lookup(root, FOLLOWUP, "c1"))
    slip, mlx = (lookup(root, *SLOTS[n][:2]) for n in ("mem_slipstream", "mem_mlx"))
    data = {
        "us": US, "start_batch": START_BATCH, "shape_labels": SHAPES, "verdicts": VERDICTS,
        "races": all_races, "recording": recording,
    }  # fmt: skip
    reps = len(b1_runs(root, US, "mixed"))
    fill = {n: slot(root, n) for n in SLOTS} | {
        "hook": hook(root, mark=True),
        "mem_width": f"{100 * slip / mlx:.2f}",
        "target": f'<span data-src="C1_MIN" data-fmt="target">{hl.C1_MIN}</span>',
        "reps": f'<span data-src="{RESULTS}/b1" data-fmt="reps">{reps}</span>',
        "wordmark": (BRAND / "wordmark.svg").read_text().strip(),
        "favicon": "data:image/svg+xml," + urllib.parse.quote((BRAND / "logo.svg").read_text()),
        "data": json.dumps(data, separators=(",", ":")).replace("</", "<\\/"),
    }
    return re.sub(r"\{\{(\w+)\}\}", lambda m: fill[m.group(1)], TEMPLATE.read_text())


MARKED = re.compile(r'<span data-src="([^"#]+)(?:#([^"]+))?" data-fmt="(\w+)">([^<]*)</span>')
JS_TEXT = re.compile(r'"(?:[^"\\\n]|\\.)*"|`(?:[^`\\]|\\.)*`')
OUTSIDE = re.compile(
    r"""(?<![-\w])(?:src|href|action)\s*=\s*(?!["']?data:)|url\(\s*(?!["']?data:)|@import"""
    r"""|fetch\(|XMLHttpRequest|WebSocket|EventSource|sendBeacon|import\("""
)


def check_page(page: str, root: Path = ROOT) -> list[str]:
    """Problems with the numbers and the outside references of a built page."""
    bad = []
    for file, path, fmt, text in MARKED.findall(page):
        if fmt == "reps":
            want = str(len(b1_runs(root, US, "mixed")))
        elif fmt == "target":
            want = str(hl.C1_MIN)
        else:
            want = html.escape(FORMATS[fmt](lookup(root, file, path)))
        if text != want:
            bad.append(f"page says {text!r}, {file}#{path} says {want!r}")

    raw = re.search(r'<script id="data"[^>]*>(.*?)</script>', page, re.S).group(1)
    data = json.loads(raw)
    for r in data["races"]:
        for lane in r["lanes"]:
            speeds = [p["result"]["batches"][str(r["batch"])]["output_tokens_per_s"]
                      for _, p in b1_runs(root, lane["engine"], r["shape"])]  # fmt: skip
            row = lookup(root, lane["src"], f"result.batches.{r['batch']}")
            note = lane_note(lane["engine"], [p for _, p in b1_runs(root, lane["engine"],
                                                                    r["shape"])])  # fmt: skip
            if lane["tok_s"] != statistics.median(speeds) or lane["wall_s"] != row["wall_s"] \
                    or lane["tok_s"] != row["output_tokens_per_s"] or lane["note"] != note:
                bad.append(f"race {r['shape']} {r['batch']} {lane['engine']}: not {lane['src']}")
    if data["recording"] != json.loads(RECORDING.read_text()):
        bad.append("the embedded recording is not demo/recording.json")

    text = MARKED.sub(" ", page)
    script = re.search(r"<script>(.*?)</script>", text, re.S).group(1)
    for lit in JS_TEXT.findall(re.sub(r"^\s*//.*$", "", script, flags=re.M)):
        shown = re.sub(r"\$\{(?:[^{}]|\{[^{}]*\})*\}", " ", lit)
        if re.search(r"\d", shown):
            bad.append(f"number typed into a script string: {lit[:80]}")
    copy = " ".join([*data["verdicts"].values(), *data["shape_labels"].values()])
    body = re.sub(r"<(script|style|svg).*?</\1>", " ", text, flags=re.S)
    body = re.sub(r"<[^>]+>", " ", body)
    bad += [f"number without a source in the page text: {n.text}"
            for n in extract_numbers(html.unescape(body + copy))]  # fmt: skip

    code = page.replace(raw, "")
    bad += [f"outside reference: {code[m.start():m.start() + 60]!r}"
            for m in OUTSIDE.finditer(code)]  # fmt: skip
    dashes = {chr(0x2013), chr(0x2014)}
    if dashes & set(page + json.dumps(data, ensure_ascii=False)):
        bad.append("a banned dash on the page")
    return bad


def check(root: Path = ROOT) -> list[str]:
    page = PAGE.read_text()
    bad = check_page(page, root)
    if build(root) != page:
        bad.append("demo/index.html is out of date: run demo/build.py")
    top = README.read_text().split("\n## ")[0]
    if hook(root, mark=False) not in " ".join(top.split()):
        bad.append("the README does not open with the hook of the page")
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.check:
        bad = check()
        for b in bad:
            print(b)
        n = len(MARKED.findall(PAGE.read_text()))
        lanes = len(races(ROOT)) * len(LABELS)
        print(f"checked {n} marked numbers and {lanes} race lanes: {len(bad)} problems")
        return 1 if bad else 0
    PAGE.write_text(build())
    print(f"wrote {PAGE.relative_to(ROOT)}, {PAGE.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
