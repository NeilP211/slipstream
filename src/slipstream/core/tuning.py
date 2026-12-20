"""Performance defaults, each set by an interleaved A/B (bench/micro/perf_ab.py, results in
results/provisional/perf_ab.json). A flag stays off, or a value at its old setting, unless
its A/B won: medians over 5 alternations with non-overlapping interquartile ranges, and the
full test suite passing with the new value. In the first (provisional) run no candidate won,
so every value below is the old behaviour."""

LOOKAHEAD = False  # pipeline pure decode steps with mx.async_eval (Engine lookahead)
KERNEL_SPAN = 4  # blocks per thread of the weighted-sum kernel
KERNEL_TG_SCORES = 64  # threads per threadgroup of the scores kernel
KERNEL_TG_WSUM = 128  # threads per threadgroup of the weighted-sum kernel
SPEC_GRAPH = "steps"  # speculative iteration: "steps", "tail" or "full" (spec.SpecController)
