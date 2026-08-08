import pytest

from app.evaluation.api import service


@pytest.fixture(autouse=True)
def isolate_evaluation_service() -> None:
    """Keep deterministic unit metrics independent from persisted demo runs."""
    service._records.clear()
    service._reports.clear()
    service._bad_cases.clear()
    service._sft_candidates.clear()
    service._hydrated = True
    yield
    service._records.clear()
    service._reports.clear()
    service._bad_cases.clear()
    service._sft_candidates.clear()
