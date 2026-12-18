"""Every seeded bug in mutants.py must make the property tests or the O9 simulation fail."""

import pytest
from hypothesis import HealthCheck, Phase, settings
from hypothesis.stateful import run_state_machine_as_test
from mutants import ALLOCATOR_MUTANTS, SCHEDULER_MUTANTS, SPEC_MUTANTS
from schedsim import SimFailure, run_sim
from test_blocks_stateful import AllocatorMachine

from slipstream.core.blocks import BlockAllocator
from slipstream.core.fake import KVIntegrityError

# Generation only (no shrinking): a mutant only has to be caught, not minimized.
CATCH = settings(
    max_examples=500,
    phases=[Phase.generate],
    database=None,
    derandomize=True,
    deadline=None,
    suppress_health_check=list(HealthCheck),
)
SIM_SEEDS = 200
REF_MISMATCH = r"^I2: block \d+ has ref \d+ but \d+ table entries"
ALLOCATOR_FAILURES = {
    "missing_decref_on_finish": REF_MISMATCH,
    "evicts_live_block": r"^(free list has duplicates|I1: a block is in two states)",
    "publishes_partial_block": r"^partial block \d+ is published",
    "hash_entry_left_after_eviction": r"^I3: index and blocks disagree on count",
}
SCHEDULER_FAILURES = {
    "publish_before_commit": (SimFailure, r"^I5: seq \d+ writes block"),
    "wrong_slot_at_block_boundary": (KVIntegrityError, r"slot \d+ written twice in one step"),
    "preempted_victim_keeps_a_block": (AssertionError, REF_MISMATCH),
}
SPEC_K = 1  # with K = 1 the first failure is the publish check; larger K trips the index guard
SPEC_FAILURES = {
    "publishes_tentative_rows": (SimFailure, r"^tentative rows published: seq \d+"),
}


@pytest.mark.mutants
@pytest.mark.parametrize("name", sorted(ALLOCATOR_MUTANTS))
def test_allocator_mutant_is_caught(name):
    check_allocator_mutant(name)


def check_allocator_mutant(name):
    with ALLOCATOR_MUTANTS[name]():
        with pytest.raises(AssertionError, match=ALLOCATOR_FAILURES[name]):
            run_state_machine_as_test(AllocatorMachine, settings=CATCH)


@pytest.mark.mutants
def test_machine_passes_without_mutants():
    run_state_machine_as_test(AllocatorMachine, settings=CATCH)


@pytest.mark.mutants
@pytest.mark.parametrize("name", sorted(SCHEDULER_MUTANTS))
def test_scheduler_mutant_is_caught(name):
    """Each seeded scheduler bug must fail the O9 simulation on at least one of its seeds."""
    check_scheduler_mutant(name)


def check_scheduler_mutant(name):
    error, pattern = SCHEDULER_FAILURES[name]
    with SCHEDULER_MUTANTS[name]():
        with pytest.raises(error, match=pattern):
            for seed in range(SIM_SEEDS):
                run_sim(seed)


@pytest.mark.mutants
@pytest.mark.parametrize("name", sorted(SPEC_MUTANTS))
def test_spec_mutant_is_caught(name):
    """Each seeded speculation bug must fail the O9 simulation with speculation."""
    error, pattern = SPEC_FAILURES[name]
    with SPEC_MUTANTS[name]():
        with pytest.raises(error, match=pattern):
            for seed in range(SIM_SEEDS):
                run_sim(seed, spec_k=SPEC_K)


@pytest.mark.mutants
def test_spec_simulation_passes_without_mutants():
    for seed in range(SIM_SEEDS):
        run_sim(seed, spec_k=SPEC_K)


@pytest.mark.mutants
@pytest.mark.parametrize("check, name", [
    (check_allocator_mutant, "missing_decref_on_finish"),
    (check_scheduler_mutant, "preempted_victim_keeps_a_block"),
])
def test_unrelated_exception_is_not_mutant_detection(monkeypatch, check, name):
    def broken_check(self, tables):
        raise RuntimeError("unrelated failure")

    monkeypatch.setattr(BlockAllocator, "check", broken_check)
    with pytest.raises(RuntimeError, match="unrelated failure"):
        check(name)


@pytest.mark.mutants
def test_simulation_passes_without_mutants():
    for seed in range(SIM_SEEDS):
        run_sim(seed)
