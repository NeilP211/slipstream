"""Every seeded bug in mutants.py must make the property tests fail."""

import pytest
from hypothesis import HealthCheck, Phase, settings
from hypothesis.stateful import run_state_machine_as_test
from mutants import ALLOCATOR_MUTANTS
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


@pytest.mark.mutants
@pytest.mark.parametrize("name", sorted(ALLOCATOR_MUTANTS))
def test_allocator_mutant_is_caught(name):
    with ALLOCATOR_MUTANTS[name]():
        with pytest.raises(Exception):  # noqa: B017 - any failure of the machine counts
            run_state_machine_as_test(AllocatorMachine, settings=CATCH)


@pytest.mark.mutants
def test_machine_passes_without_mutants():
    run_state_machine_as_test(AllocatorMachine, settings=CATCH)
