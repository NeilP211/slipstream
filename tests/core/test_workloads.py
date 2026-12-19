"""bench/load/workloads.py on small inputs: BurstGPT filtering, clipping and seeded sampling,
prompt text cut to a token length, and the Mooncake to replay-trace converter. No network and
no downloaded files, so this runs on Linux CI."""

import json
import sys
from pathlib import Path

import pytest

from slipstream.core.trace import parse_lines

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench" / "load"))
import workloads as wl  # noqa: E402

CSV = """Timestamp,Model,Request tokens,Response tokens,Total tokens,Log Type
5,ChatGPT,472,18,490,Conversation log
6,ChatGPT,3000,10,3010,Conversation log
7,GPT-4,100,0,100,Conversation log
8,ChatGPT,0,12,12,Conversation log
9,ChatGPT,50,400,450,Conversation log
10,ChatGPT,60,70,130,API log
11,GPT-4,80,0,80,API log
"""


def _csv(tmp_path: Path) -> Path:
    p = tmp_path / "b.csv"
    p.write_text(CSV)
    return p


def test_burstgpt_keeps_conversation_rows_with_a_response_and_counts_the_rest(tmp_path):
    rows, st = wl.read_burstgpt(_csv(tmp_path))
    assert [(r.prompt, r.output) for r in rows] == [(472, 18), (3000, 10), (50, 400)]
    assert st["rows_total"] == 7 and st["kept"] == 3
    assert st["dropped_api_log"] == 2
    assert st["dropped_failed"] == 1  # conversation row with 0 response tokens
    assert st["dropped_empty_prompt"] == 1
    assert st["prompt_clipped"] == 1 and st["prompt_clip_rate"] == pytest.approx(1 / 3)
    assert st["output_clipped"] == 1 and st["output_clip_rate"] == pytest.approx(1 / 3)
    assert st["prompt_clip"] == 2048 and st["output_clip"] == 256


def test_burstgpt_rejects_an_unexpected_header(tmp_path):
    p = tmp_path / "b.csv"
    p.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="column"):
        wl.read_burstgpt(p)


def _rows(n: int):
    return [wl.BurstRow(float(i), 10 + i, 1 + i % 300) for i in range(n)]


def test_sampling_is_seeded_clipped_and_disjoint_across_seeds():
    rows = _rows(4000)
    a = wl.sample_lengths(rows, 300, seed=1)
    assert a == wl.sample_lengths(rows, 300, seed=1)
    b = wl.sample_lengths(rows, 300, seed=2)
    assert {s.row for s in a}.isdisjoint({s.row for s in b})
    assert len({s.row for s in a}) == 300  # without replacement while the pool lasts
    for s in a + b:
        r = rows[s.row]
        assert s.prompt == min(r.prompt, 2048) and s.output == min(r.output, 256)


class WordTokenizer:
    """One token per space-separated word; round-trips exactly."""

    def encode(self, text, add_special_tokens=True):
        return [int(w[1:]) for w in text.split()]

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(f"w{i}" for i in ids)


def test_text_requests_cut_wikitext_ids_to_the_sampled_length():
    ids = list(range(5000))
    lengths = [wl.Sampled(0, 7, 3), wl.Sampled(1, 100, 9), wl.Sampled(2, 1, 1)]
    reqs = wl.text_requests(lengths, ids, WordTokenizer(), seed=2)
    assert [r["prompt_tokens"] for r in reqs] == [7, 100, 1]
    assert [r["target_prompt_tokens"] for r in reqs] == [7, 100, 1]
    assert [r["max_tokens"] for r in reqs] == [3, 9, 1]
    words = [int(w[1:]) for w in reqs[1]["prompt"].split()]
    assert words == list(range(words[0], words[0] + 100))  # a contiguous window
    assert reqs == wl.text_requests(lengths, ids, WordTokenizer(), seed=2)
    with pytest.raises(ValueError, match="longer"):
        wl.text_requests([wl.Sampled(0, 6000, 1)], ids, WordTokenizer(), seed=2)


MOONCAKE = [
    {"timestamp": 0, "input_length": 1100, "output_length": 40, "hash_ids": [0, 1, 2]},
    {"timestamp": 1500, "input_length": 1030, "output_length": 3, "hash_ids": [0, 1, 7]},
    {"timestamp": 2250, "input_length": 500, "output_length": 0, "hash_ids": [9]},
]


def test_mooncake_calls_scale_lengths_and_share_tokens_per_hash_id():
    allowed = list(range(100, 1100))
    calls, st = wl.mooncake_calls(MOONCAKE, scale=16, tokenizer_id="org/tok", allowed=allowed,
                                  name="conv")  # fmt: skip
    assert [len(c["prompt_token_ids"]) for c in calls] == [69, 65, 32]  # ceil(len / 16)
    assert [c["max_new_tokens"] for c in calls] == [3, 1, 1]  # ceil(out / 16), at least 1
    assert [c["arrival_s"] for c in calls] == [0.0, 1.5, 2.25]  # milliseconds to seconds
    assert {c["tokenizer"] for c in calls} == {"org/tok"}
    a, b = calls[0]["prompt_token_ids"], calls[1]["prompt_token_ids"]
    assert a[:64] == b[:64]  # hash blocks 0 and 1 shared
    assert a[64:69] == wl.block_tokens(2, 32, allowed)[:5]
    assert b[64:65] == wl.block_tokens(7, 32, allowed)[:1]
    assert wl.block_tokens(2, 32, allowed) != wl.block_tokens(7, 32, allowed)
    assert all(t in set(allowed) for c in calls for t in c["prompt_token_ids"])
    assert st == {"calls": 3, "prompt_tokens": 166, "distinct_hash_ids": 5, "short_hash_rows": 0,
                  "scale": 16, "block_tokens": 32}  # fmt: skip
    # the same hash id gives the same tokens in another run, and the output parses as a trace
    again, _ = wl.mooncake_calls(MOONCAKE, 16, "org/tok", allowed, name="conv")
    assert again == calls
    parsed = parse_lines(json.dumps(c) for c in calls)
    assert [p.call_id for p in parsed] == ["conv-0", "conv-1", "conv-2"]


def test_mooncake_scale_must_divide_the_512_token_block():
    with pytest.raises(ValueError, match="divide"):
        wl.mooncake_calls(MOONCAKE, scale=3, tokenizer_id="t", allowed=[5])


def test_mooncake_trace_replays_with_prefix_hits_on_the_fake_runner(tmp_path):
    from slipstream.replay import ReplayConfig, run_replay

    calls, _ = wl.mooncake_calls(MOONCAKE * 2, 16, "org/tok", list(range(100, 1100)))
    p = tmp_path / "m.jsonl"
    p.write_text("".join(json.dumps(c) + "\n" for c in calls))
    res = run_replay(p, ReplayConfig(runner="fake", kv_blocks=256, timing="closed"))
    assert res.summary["errors"] == 0 and res.summary["hit_ratio"] > 0
