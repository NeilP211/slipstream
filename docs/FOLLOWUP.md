# Follow-up pass: request rate with a working baseline, attention cost with the lid open

Design written on 2026-12-26, before any number of this pass existed. The registered study (the two quiet
passes of 2026-12-22 to 2026-12-24, [RESULTS.md](RESULTS.md)) is finished. Its results, files and verdicts do
not change, and they stay the first thing reported. Whatever this pass measures is a follow-up, is called
that wherever it appears, lives in `results/followup/`, and is reported whichever way it comes out.

The pass ran on 2026-12-26 and 2026-12-27. Its [results](#results-2026-12-27) are at the end. The design
in between is as it was before the pass.

## Why

Two parts of the registered study could not answer their question:

- **C1, request rate.** mlx_lm.server ran out of Metal memory in every run, so there was no baseline. Also,
  slipstream's own 2 s bracket did not survive its confirmation runs. C1 is "not established" for both
  reasons.
- **C3, cost of paged attention.** Every B7 and B7m run was made with the laptop lid closed.

The design below was written with those results known, and with the diagnostic of 2026-12-24 known, in which
mlx_lm.server finished 200 of 200 requests with its prompt cache off. The choices that use this knowledge
are marked "known before".

## What changes against the registered study

| | Registered | Follow-up |
|---|---|---|
| mlx_lm.server | default prompt cache (10 entries) | `--prompt-cache-size 0` on every run, tuning included |
| How the 2 s bracket is found | search with 300 requests per rate, then both ends confirmed | a walk that applies the confirmation rule itself to one rate after the other |
| Request samples of the confirmation runs | seeds 2, 6, 10 | seeds 14, 18, 22, the next three draws from the same pool |
| Engines | 7 configurations | slipstream tuned, mlx_lm.server tuned |
| B7 | one run per dtype | three runs per dtype |
| Lid | closed during B7 and B7m | open during B7 and B7m |

Everything else is as registered: model and weights, the BurstGPT lengths and their clipping, Poisson
arrivals, greedy decoding, the load client, 20 warm-up requests, the 600 s timeout, 512 MB of MLX buffer
cache for both servers, the validity rule (99% of requests at full length, 99% of prompt lengths as sent),
the limit of 100 ms on the mean time per output token, and the load gate.

The baseline flag is the only change to an engine. slipstream keeps its prefix cache on, as registered. That
gives it nothing here. Its cache reuses whole blocks of 16 tokens, and within the 220 tuning requests and
within the 520 requests of each of the three confirmation draws no two prompts begin with the same block.

**Why a walk.** In the registered study a rate found with 300 requests of one draw failed when it was judged
on 1500 requests of three draws, for every engine that had one. Repeating that procedure would most
likely repeat the outcome. The walk drops the short search and lets the registered confirmation rule find the
bracket. The rule is not touched. The price is that each rate is judged once, by three runs of 500 requests,
where the registered procedure asked for a pass in the search as well. A walk stops at the first rate whose
verdict changes, so chance can end it a step early. All rates use the same three request samples, for both
engines, which makes that less likely and the comparison between the engines a paired one.

## Gate and conditions

- A point starts only when the 1-minute load average is at most 2.2 (the amended line of 2026-12-22) and no
  thermal limit is reported. Same code as in the registered passes.
- B7 and B7m points also wait for the lid to be open. The other points do not, but the lid state is recorded
  at the start and end of every point.
- The pass runs on AC power, detached under `caffeinate -i`. Lid, sleep, display and power source are read
  from the power log of macOS afterwards and stated with the results.
- A B7 or B7m run during which the lid was closed does not count as a lid-open run and is reported as such.

## Points, in order

Requests per run include the 20 warm-ups. The estimate for a load run is requests / rate, plus a minute per
confirmation run for the server's start and the last answers. The times of B7 and B7m are those of the
registered pass.

| Step | What runs | Estimate |
|---|---|---|
| 1 | B7: float16 and bfloat16, 3 runs each, ABBA order | 0.4 h |
| 2 | B7m: slipstream kernel, slipstream gather, mlx-lm in process, 3 runs each, ABBA order | 0.2 h |
| 3 | Tuning of mlx_lm.server: the registered protocol, grid and seed, 220 requests per run, 8 runs at 0.25 req/s and one at 0.5 if the default passes at 0.25 | 2.1 h |
| 4 | B3i, the in-process twin, 2 s level only: the registered search for both engines, 320 requests per rate | 1.6 h (at most 2.5 h) |
| 5 | The walks, in rounds of 3 runs of 520 requests per engine | 3.1 h for the first round, 1.2 to 1.8 h per engine and later round |

slipstream is not tuned again. Its registered tuning was valid, had the same budget, and gave 1024 prompt
tokens per step and 4 segments. For mlx-lm, step 4 uses the configuration that step 3 finds.

**The walk.** Rates come from the registered grid: 0.25, 0.2726, 0.2973, 0.3242, 0.3536, 0.3856, 0.4205, 0.4585
and 0.5 req/s, a factor of 2^(1/8) apart. A rate passes under the registered confirmation rule: over the 1500
timed requests of its three runs the p99 time to first token is at most 2 s and the mean time per output
token at most 100 ms, and at least 2 of the 3 runs meet both alone. From its first rate an engine goes up
while rates pass and down while they fail, one step at a time, until a passing and a failing rate are
neighbours. These two are its bracket. An engine that fails at 0.25 has no passing rate, as registered; one
that passes at 0.5 has no failing rate.

- mlx_lm.server starts at 0.25, the lowest registered rate. Known before: in process it missed 2 s there by
  a little (p99 2.09 s).
- slipstream starts at 0.3536, the step below the rate that failed its registered confirmation. Known
  before: 0.3856 had a p99 of 2.40 s over the registered confirmation runs, and 0.3536 passed the registered
  search with 1.87 s.
- A round runs the current rate of every engine that is not finished, three times, in ABBA order.

**Arithmetic wall time.** 7.4 h for steps 1 to 5 with one round, 8.8 h with the expected second round for
slipstream, plus gate waits (registered pass: half a minute per point on average). The pass is at most 14 h:

**Cut rule.** Before a round starts, the time of all finished points and their gate waits is added to the
estimate of the whole round. If the sum is above 13 h, the round does not start and the walks end there. A
bracket end that was not measured for this reason is not confirmed.

**Kill rule.** If no mlx_lm.server configuration has a valid tuning run, steps 4 and 5 are not run: the changed
flag did not give a working baseline.

A run that fails for reasons of the harness is tried once more. If it fails again the pass stops and
says so. A run in which a server fails its requests is a result, is kept, and is judged by the validity rule.

## How the results are judged

**C1.** The claim, its bar and the code are the registered ones: the passing rate of slipstream is at least
1.2 times the failing rate of the tuned mlx_lm.server at a p99 of 2 s, computed by `c1` in
`bench/figures/headline.py`. The ratio is the interval from (slipstream passes / mlx-lm fails) to (slipstream fails
/ mlx-lm passes), and it exists only if every run behind both brackets is valid and both ends of both are
confirmed. The in-process ratio must exist, and if the two intervals do not overlap the lower one counts.

| Outcome | When |
|---|---|
| established | the lower end of the interval is at least 1.2 |
| refuted | the interval exists and its upper end is below 1.2 |
| not established | anything else, with the reason: an invalid run, an unmeasured end, or an interval that contains 1.2 or has no upper end while its lower end is below 1.2 |

An mlx-lm that fails at 0.25 gives a ratio without an upper end, because no lower rate is tried. Its true
failing rate may be lower, so the lower end of the ratio is then a cautious one. On this grid slipstream has
to pass at 0.3242 to reach 1.2 against 0.25. The confirmed bracket of slipstream is reported on its own as
well, whatever happens to the baseline. No other claim is drawn from the 1 s and 4 s levels.

**C3.** The verdict of C3 (and K3) stays the registered one, from the lid-closed runs. The follow-up is put next
to it:

- B7: for each dtype, shape and path (kernel and gather over dense), the registered ratio beside the median and
  range of the three lid-open runs, and whether it lies inside that range. For the uniform batches of 8 or
  more in bfloat16, also on which side of the 1.5 line each one falls.
- B7m: for each engine and shape, the medians of the three runs each, their ratio (open / closed), and
  whether the two ranges overlap.

The two sets were run days apart, so a difference is not proof that the lid caused it, and three runs
cannot show that there is no difference smaller than their spread.

## Commands

```
uv run python bench/followup.py --run --quiet     # or continue an interrupted pass
uv run python bench/followup.py --status          # last line: complete, or incomplete with what is next
uv run python bench/followup.py --stop            # ends the pass and its server; finished runs are kept
uv run python bench/followup_report.py            # after the pass: verdict, comparison, conditions
```

A resumed pass reuses finished runs only if the git revision is unchanged, so nothing is committed while it
is under way.

## Results (2026-12-27)

Everything in this section is a follow-up. The registered verdicts stand: C1 is "not established" there, and
C3 is above its line. The numbers are in `results/followup/summary.json`, which `bench/followup_report.py`
computes from the raw files; `tests/core/test_followup.py` recomputes the verdicts and the summary from the
committed request records.

### C1: established in the follow-up, with a narrow pass on slipstream's side

| Engine | Rate, req/s | p99 TTFT of 1500 requests (95% bootstrap) | Each run alone, seeds 14, 18, 22 | Requests over 2 s | Mean time per token | At 2 s |
|---|---|---|---|---|---|---|
| slipstream, tuned | 0.3536 | 1.979 s (1.78 to 2.10) | 2.05, 1.98, 1.66 s | 15 | 56 ms | pass |
| slipstream, tuned | 0.3856 | 1.998 s (1.75 to 2.13) | 2.13, 2.00, 1.41 s | 15 | 59 ms | pass |
| slipstream, tuned | 0.4205 | 2.030 s (1.81 to 2.24) | 2.18, 2.10, 1.52 s | 17 | 65 ms | fail |
| mlx_lm.server, tuned, prompt cache off | 0.25 | 2.682 s (2.31 to 3.18) | 3.35, 2.63, 2.11 s | 45 | 42 ms | fail |

All 12 runs are valid: every request came back at full length. slipstream's bracket is [0.386, 0.420) req/s and
mlx_lm.server's is [none, 0.250). The lower end of the ratio is 0.3856 / 0.25 = 1.54, above the bar of 1.2, and
it has no upper end because no lower rate was tried. The in-process search gives [1.68, 2.00] (slipstream
[0.500, 0.545), mlx-lm [0.273, 0.297), not confirmed). The two intervals overlap, so the HTTP one counts, and
by the rule above C1 is established. What to know before quoting it:

- **slipstream passed by very little.** With 1500 requests a rate passes with at most 15 of them over 2 s, and
  both passing rates had exactly 15. The margins are 21 ms and 2 ms, and both 95% intervals contain 2 s. On the
  registered draws the same 0.3856 req/s failed with a p99 of 2.40 s. Between 0.3536 and 0.4205 req/s the p99 moves
  only from 1.98 to 2.03 s, so a small change in the requests or the machine can move the bracket by more than
  one step. The claim needs a pass at 0.3242 req/s or above. That rate itself was not run.
- **mlx_lm.server did not fail by little.** Each of its three runs is above 2 s alone, and so is the whole 95%
  interval.
- **An observation outside the design:** on each of the three request draws, slipstream's p99 at 0.4205 req/s is
  lower than mlx_lm.server's at 0.25. This does not depend on where the 2 s line is.
- **slipstream's tokens come more slowly at these rates**, 56 to 65 ms per token against 42 ms for mlx_lm.server
  at its lower rate. Both are inside the limit of 100 ms.
- **The baseline has a flag that is not its default.** With its default prompt cache the server ran out of
  memory in the registered pass, and nothing here changes that. All 7 tuning configurations were valid with the
  cache off, with a p99 of 2.18 to 2.83 s at 0.25 req/s on the tuning draw. The winner has a prompt concurrency of
  1, a decode concurrency of 8 and a prefill step of 512.
- llama-server was not part of the pass, so this says nothing about it.

### C3: the verdict does not move

**B7, attention path over dense.** The registered run had the lid closed. The follow-up column is the median
and range of three runs with the lid open, and "inside" says whether the registered ratio lies in that range,
before rounding.

| Dtype, shape | Kernel: registered | Kernel: follow-up | Inside | Gather: registered | Gather: follow-up | Inside |
|---|---|---|---|---|---|---|
| bfloat16 B1 T1024 | 1.87 | 2.86 (1.83 to 2.88) | yes | 2.75 | 4.04 (2.69 to 4.05) | yes |
| bfloat16 B1 T4096 | 2.20 | 2.12 (2.10 to 3.31) | yes | 3.19 | 2.92 (2.89 to 3.75) | yes |
| bfloat16 B8 T1024 | 1.53 | 1.53 (1.52 to 1.53) | no | 1.99 | 2.00 (2.00 to 2.01) | no |
| bfloat16 B8 T2048 | 2.05 | 1.80 (1.76 to 1.82) | no | 2.31 | 2.40 (2.38 to 2.41) | no |
| bfloat16 B32 T512 | 2.19 | 1.82 (1.81 to 1.83) | no | 2.54 | 2.68 (2.68 to 2.68) | no |
| bfloat16 B8 1x4096+7x256 | 0.91 | 0.88 (0.78 to 0.89) | no | 2.17 | 2.47 (2.29 to 2.50) | no |
| bfloat16 B32 2x2048+30x128 | 1.04 | 1.06 (1.05 to 1.06) | no | 3.33 | 4.02 (4.01 to 4.04) | no |
| float16 B1 T1024 | 2.50 | 2.50 (2.48 to 2.54) | yes | 3.91 | 3.74 (3.58 to 3.79) | no |
| float16 B1 T4096 | 1.60 | 2.34 (1.62 to 2.37) | no | 2.89 | 3.16 (2.90 to 3.65) | no |
| float16 B8 T1024 | 1.30 | 1.30 (1.29 to 1.36) | yes | 2.10 | 2.10 (2.09 to 2.42) | yes |
| float16 B8 T2048 | 1.48 | 1.47 (1.44 to 1.48) | no | 2.48 | 2.49 (2.48 to 2.51) | yes |
| float16 B32 T512 | 1.52 | 1.50 (1.48 to 1.51) | no | 2.82 | 2.80 (2.79 to 2.80) | no |
| float16 B8 1x4096+7x256 | 0.67 | 0.75 (0.69 to 0.77) | no | 2.31 | 2.53 (2.40 to 2.56) | no |
| float16 B32 2x2048+30x128 | 0.93 | 0.92 (0.92 to 0.92) | no | 4.23 | 4.21 (4.20 to 4.22) | no |

- The bfloat16 kernel on uniform batches of 8 or more is above 1.5 in both sets: 1.53, 2.05 and 2.19 registered,
  1.53, 1.80 and 1.82 in the follow-up. The two larger ones came out lower with the lid open.
- 8 of the 28 registered ratios lie inside the follow-up range. On batches of 8 or more that range is less than
  0.05 wide in 13 of 20 cases, so lying outside it can be a small difference. The differences do not all go the
  same way: gather on the bfloat16 batch of 32 with mixed lengths is 4.02 against 3.33.
- At batch 1 the follow-up runs disagree with each other (1.83, 2.86 and 2.88 for the bfloat16 kernel at 1024
  tokens), so the comparison says nothing there.

**B7m, decode step in the real model.** Each cell is the registered median / the follow-up median in ms, then
follow-up over registered. "Overlap" means that the ranges of the three runs on each side overlap.

| Shape | slipstream, kernel | slipstream, gather | mlx-lm in process |
|---|---|---|---|
| B1 T1024 | 22.3 / 22.1, 0.99, overlap | 24.4 / 24.6, 1.01, overlap | 16.2 / 16.3, 1.01, overlap |
| B1 T4096 | 31.2 / 31.8, 1.02, overlap | 37.9 / 38.1, 1.00, overlap | 20.4 / 20.7, 1.02, overlap |
| B8 T1024 | 67.1 / 57.0, 0.85 | 80.9 / 78.1, 0.97 | 48.6 / 44.2, 0.91 |
| B8 T2048 | 91.9 / 79.2, 0.86 | 116.6 / 113.6, 0.97 | 59.2 / 56.8, 0.96 |
| B32 T512 | no number | no number | 69.6 / 63.2, 0.91 |
| B8 1x4096+7x256 | 62.9 / 54.3, 0.86 | 133.3 / 129.6, 0.97 | 62.9 / 61.4, 0.98 |
| B32 2x2048+30x128 | 87.4 / 78.6, 0.90 | 214.3 / 199.4, 0.93 | 80.1 / 65.5, 0.82 |

- At batch 1 nothing changed: all six ratios are 0.99 to 1.02 and all ranges overlap.
- On batches of 8 or more every follow-up median is lower and no ranges overlap: 0.85 to 0.90 of the registered
  step for the kernel, 0.93 to 0.97 for gather, 0.82 to 0.98 for mlx-lm. The lid is one possible cause; the two
  sets were also run days apart.
- The mlx-lm runs went over the memory budget again (10.45 to 10.77 GiB against 9.31) and grew swap by up to
  2380 MB, so its large batches may be slowed by that. slipstream has no number on B32 T512 because too few of its
  steps decode the whole batch, as in the registered pass.

### Conditions

- 32 points at revision b7f7e32, from 20:14:28 on 2026-12-26 to 06:24:36 on 2026-12-27 (US Eastern): 10.17 h. The
  arithmetic said 8.8 h for two rounds. slipstream passed 0.3856, so there was a third. Neither the cut rule nor the
  kill rule applied, and no point was repeated.
- 13 points waited at the load gate, 24.5 minutes in total. The 1-minute load was at most 2.19 at the start of a
  point and at most 4.12 at the end of one.
- The power log (`results/followup/power_events.txt`) shows no sleep, no closed lid, and AC power throughout. The
  lid was open at the start and end of every point. The display was on for 12 minutes in all, in short spells
  between 20:59 and 22:41, so something woke it, most likely a touch. The spells lie after the last B7m run and
  before the end of the tuning, none in B7, B7m, the in-process search or the walks. The longest, 21:01:58 to 21:12:19, is in
  the first tuning run, of the default configuration, which the grid ran again later (p99 2.96 s, then 2.82 s).
- No thermal limit was reported. Swap grew by 248 MB in one slipstream run at 0.3536 req/s. No server came near the
  memory budget (largest 5.50 GiB).
- One edit was made to the raw files before they were committed: in the `command` field, the absolute path of the
  checkout was replaced by `.`.
