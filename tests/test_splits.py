from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from covid_cxr import splits


def _cohort(patients: int = 300, seed: int = 0) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    images_each = rng.integers(1, 5, patients)
    sick = rng.random(patients) < 0.2
    patient = pd.Series(np.repeat([f"p{i}" for i in range(patients)], images_each))
    positive = pd.Series(np.repeat(sick, images_each))
    return patient, positive


def test_no_patient_is_on_two_sides() -> None:
    patient, positive = _cohort()

    parts = splits.patient_split(patient, positive, seed=0)

    splits.assert_no_patient_overlap(patient, parts)
    assert set(parts) == {"train", "validation", "test"}


def test_the_parts_have_the_requested_sizes_and_the_same_share_of_patients() -> None:
    patient, positive = _cohort(patients=1000)

    parts = splits.patient_split(patient, positive, validation=0.15, test=0.15, seed=0)

    shares = parts.value_counts(normalize=True)
    assert shares["test"] == pytest.approx(0.15, abs=0.03)
    assert shares["validation"] == pytest.approx(0.15, abs=0.03)
    rates = positive.groupby(parts).mean()
    assert rates.max() - rates.min() < 0.04


def test_the_split_depends_only_on_the_seed() -> None:
    patient, positive = _cohort()

    first = splits.patient_split(patient, positive, seed=3)

    assert first.equals(splits.patient_split(patient, positive, seed=3))
    assert not first.equals(splits.patient_split(patient, positive, seed=4))


def test_impossible_shares_are_rejected() -> None:
    patient, positive = _cohort()

    with pytest.raises(ValueError):
        splits.patient_split(patient, positive, validation=0.6, test=0.5)


def test_an_overlap_is_reported() -> None:
    patient = pd.Series(["a", "a", "b"])
    parts = pd.Series(["train", "test", "test"])

    with pytest.raises(AssertionError, match="1 patients"):
        splits.assert_no_patient_overlap(patient, parts)
