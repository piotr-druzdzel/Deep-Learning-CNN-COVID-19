"""Splits that keep every patient on one side."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def patient_split(
    patients: pd.Series,
    positive: pd.Series,
    *,
    validation: float = 1 / 7,
    test: float = 1 / 7,
    seed: int = 0,
) -> pd.Series:
    """Assign each image to "train", "validation" or "test" so that no patient is split.

    Several X-rays of one patient look alike. If some are trained on and others tested on, the
    test rewards recognising the patient, not the disease. The classes keep roughly the same
    proportion in every part. A part is one fold of a stratified grouped k-fold, so its share is
    rounded to one k-th: the default is five sevenths for training and one seventh each for
    validation and test.
    """
    if not 0 < validation < 1 or not 0 < test < 1 or validation + test >= 1:
        raise ValueError("validation and test must be shares that leave room for training")
    result = pd.Series("train", index=patients.index, dtype="object")
    rest = np.arange(len(patients))
    for name, share in (("test", test), ("validation", validation / (1 - test))):
        folds = StratifiedGroupKFold(n_splits=round(1 / share), shuffle=True, random_state=seed)
        _, held_out = next(
            folds.split(rest, positive.iloc[rest].to_numpy(), patients.iloc[rest].to_numpy())
        )
        result.iloc[rest[held_out]] = name
        rest = np.delete(rest, held_out)
    return result


def assert_no_patient_overlap(patients: pd.Series, parts: pd.Series) -> None:
    """Raise if any patient has images in more than one part."""
    counts = pd.DataFrame({"patient": patients, "part": parts}).groupby("patient")["part"].nunique()
    shared = counts[counts > 1]
    if len(shared):
        raise AssertionError(
            f"{len(shared)} patients are in more than one part, e.g. {shared.index[0]}"
        )
