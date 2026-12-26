# Follow-up pass: request rate with a working baseline, attention cost with the lid open

Design written on 2026-12-26, before any number of this pass existed. The registered study (the two quiet
passes of 2026-12-22 to 2026-12-24, [RESULTS.md](RESULTS.md)) is finished. Its results, files and verdicts do
not change, and they stay the first thing reported. Whatever this pass measures is a follow-up, is called
that wherever it appears, lives in `results/followup/`, and is reported whichever way it comes out.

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
