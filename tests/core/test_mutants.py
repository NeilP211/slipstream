"""Every seeded bug in mutants.py must make the property tests or the O9 simulation fail."""

import pytest
from hypothesis import HealthCheck, Phase, settings
from hypothesis.stateful import run_state_machine_as_test
from mutants import ALLOCATOR_MUTANTS, SCHEDULER_MUTANTS
from schedsim import run_sim
from test_blocks_stateful import AllocatorMachine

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


@pytest.mark.mutants
@pytest.mark.parametrize("name", sorted(ALLOCATOR_MUTANTS))
def test_allocator_mutant_is_caught(name):
    with ALLOCATOR_MUTANTS[name]():
        with pytest.raises(Exception):  # noqa: B017 - any failure of the machine counts
            run_state_machine_as_test(AllocatorMachine, settings=CATCH)


@pytest.mark.mutants
def test_machine_passes_without_mutants():
    run_state_machine_as_test(AllocatorMachine, settings=CATCH)


@pytest.mark.mutants
@pytest.mark.parametrize("name", sorted(SCHEDULER_MUTANTS))
def test_scheduler_mutant_is_caught(name):
    """Each seeded scheduler bug must fail the O9 simulation on at least one of its seeds."""
    with SCHEDULER_MUTANTS[name]():
        for seed in range(SIM_SEEDS):
            try:
                run_sim(seed)
            except Exception:  # any failure of the simulation counts
                return
    pytest.fail(f"mutant {name} survived {SIM_SEEDS} seeds")


@pytest.mark.mutants
def test_simulation_passes_without_mutants():
    for seed in range(SIM_SEEDS):
        run_sim(seed)
