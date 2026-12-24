"""The three experiments. Each writes its numbers to ``results/`` as JSON and its per-image
predictions as CSV, so that every figure and every number of the README can be traced.

1. ``shortcut``     the classic setup: healthy children against COVID-19 patients from elsewhere
2. ``multisource``  five collections of adults, a pretrained network, a hospital it has not seen
3. ``samehospital`` both classes from one hospital and one machine: the honest measurement
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from covid_cxr import manifest as manifest_module
from covid_cxr import metrics, splits, train

ADULT_SOURCES = ("cohen", "hannover", "figure1", "actualmed", "nih")
SEVERITIES = ("NORMAL-PCR+", "MILD", "MODERATE", "SEVERE")
Log = Callable[[str], None]


@dataclass
class Data:
    """The manifest and the pixel arrays; row ``i`` of the manifest is image ``i`` of the arrays."""

    manifest: pd.DataFrame
    grey: np.ndarray
    large: np.ndarray  # the Granada images at 512 x 512, in manifest order

    @classmethod
    def load(cls, processed: Path) -> Data:
        return cls(
            manifest=manifest_module.load(processed),
            grey=np.load(processed / "grey256.npy", mmap_mode="r"),
            large=np.load(processed / "covidgr512.npy", mmap_mode="r"),
        )

    @property
    def unique(self) -> pd.DataFrame:
        """Every image once: copies of an image already seen are left out."""
        return self.manifest[self.manifest["duplicate_of"].isna()]

    def pixels(self, rows: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.grey[rows.index.to_numpy()])


def _rounded(value: Any) -> Any:
    """Plain Python values, with floats cut to six decimals: stable, readable JSON."""
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return round(float(value), 6)
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_rounded(item) for item in value]
    return value


def write_result(results: Path, name: str, payload: dict[str, Any]) -> None:
    results.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_rounded(payload), indent=2, ensure_ascii=False) + "\n"
    (results / f"{name}.json").write_text(text, encoding="utf-8")


def write_predictions(results: Path, name: str, table: pd.DataFrame) -> None:
    folder = results / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / f"{name}.csv", index=False, float_format="%.5f")


def _save_model(models: Path, name: str, model: torch.nn.Module, config: train.TrainConfig) -> None:
    models.mkdir(parents=True, exist_ok=True)
    state = {key: value.cpu() for key, value in model.state_dict().items()}
    torch.save({"config": config.to_json(), "state": state}, models / f"{name}.pt")


# 1 ─────────────────────────────────────────────────────────────────────────────────────────


def _evaluate(
    model: torch.nn.Module,
    config: train.TrainConfig,
    device: torch.device,
    data: Data,
    rows: pd.DataFrame,
) -> tuple[dict[str, Any], np.ndarray]:
    scores = train.predict(model, data.pixels(rows), config, device)
    return metrics.summary((rows["label"] == "covid").to_numpy(), scores, seed=config.seed), scores


def _mean_of(runs: list[dict[str, Any]], key: str) -> dict[str, float]:
    values = [float(run[key]) for run in runs]
    return {
        "mean": float(np.mean(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def _aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ("accuracy", "sensitivity", "specificity", "auc")
    return {key: _mean_of(runs, key) for key in keys} | {"n": runs[0]["n"], "runs": runs}


def shortcut(
    data: Data,
    results: Path,
    device: torch.device,
    log: Log = print,
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 20,
) -> dict[str, Any]:
    """The classic setup: healthy children from one hospital against COVID-19 from elsewhere.

    A small CNN is trained from scratch three times: on whole images, with the lungs blacked out
    and with the border blacked out. Beside it, logistic regressions that see only the file.
    """
    unique = data.unique
    is_child = (unique["source"] == "kermany") & (unique["label"] == "normal")
    is_covid = (unique["source"] == "cohen") & (unique["label"] == "covid")
    frame = unique[is_child | is_covid]
    truth = frame["label"] == "covid"
    parts = splits.patient_split(frame["group"], truth, seed=0)
    splits.assert_no_patient_overlap(frame["group"], parts)
    training, validation, test = (frame[parts == name] for name in ("train", "validation", "test"))
    granada = unique[unique["source"] == "covidgr"]

    payload: dict[str, Any] = {
        "images": {name: int((parts == name).sum()) for name in ("train", "validation", "test")},
        "covid_share": float(truth.mean()),
        "views": {},
    }
    predictions = []
    for view in ("full", "frame", "centre"):
        internal_runs, external_runs = [], []
        for seed in seeds:
            config = train.TrainConfig(
                architecture="small_cnn",
                image_size=150,
                epochs=epochs,
                learning_rate=1e-3,
                weight_decay=0.0,
                pretrained=False,
                view=view,
                seed=seed,
            )
            model, _ = train.fit(
                data.pixels(training),
                (training["label"] == "covid").to_numpy(),
                data.pixels(validation),
                (validation["label"] == "covid").to_numpy(),
                config,
                device,
            )
            internal, scores = _evaluate(model, config, device, data, test)
            external, _ = _evaluate(model, config, device, data, granada)
            internal_runs.append(internal)
            external_runs.append(external)
            predictions.append(
                pd.DataFrame(
                    {
                        "image": test["image"].to_numpy(),
                        "view": view,
                        "seed": seed,
                        "truth": (test["label"] == "covid").to_numpy().astype(int),
                        "score": scores,
                    }
                )
            )
            log(
                f"shortcut {view:6s} seed {seed}: test accuracy {internal['accuracy']:.3f} "
                f"AUC {internal['auc']:.3f} | Granada AUC {external['auc']:.3f}"
            )
        payload["views"][view] = {
            "test": _aggregate(internal_runs),
            "granada": _aggregate(external_runs),
        }
    payload["without_network"] = without_network(training, test)
    write_result(results, "shortcut", payload)
    write_predictions(results, "shortcut", pd.concat(predictions))
    return payload


def _file_numbers(rows: pd.DataFrame, *, brightness: bool) -> np.ndarray:
    """What a file says about itself: width, height, their ratio, and whether it is in colour.

    With ``brightness``, also the average grey level and the contrast of the picture: two
    numbers that are computed from the pixels but know nothing about what the picture shows.
    """
    columns = [
        np.log(rows["width"]),
        np.log(rows["height"]),
        rows["width"] / rows["height"],
        rows["colour"].astype(float),
    ]
    if brightness:
        columns += [rows["mean"], rows["std"]]
    return np.column_stack(columns)


def _numbers_scores(training: pd.DataFrame, test: pd.DataFrame, *, brightness: bool) -> np.ndarray:
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(
        _file_numbers(training, brightness=brightness), (training["label"] == "covid").to_numpy()
    )
    scores: np.ndarray = model.predict_proba(_file_numbers(test, brightness=brightness))[:, 1]
    return scores


NUMBER_SETS = {"file_header": False, "file_header_and_brightness": True}


def without_network(training: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """A logistic regression on a handful of numbers about each file, instead of a network.

    If this separates the classes, they can be told apart by how their files were made.
    """
    truth = (test["label"] == "covid").to_numpy()
    return {
        name: metrics.summary(truth, _numbers_scores(training, test, brightness=flag))
        for name, flag in NUMBER_SETS.items()
    }


# 2 ─────────────────────────────────────────────────────────────────────────────────────────


def multisource(
    data: Data,
    results: Path,
    models: Path,
    device: torch.device,
    log: Log = print,
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 6,
    architecture: str = "resnet18",
) -> dict[str, Any]:
    """More data, no children's hospital, a pretrained network: tested at home and in Granada."""
    unique = data.unique
    frame = unique[unique["source"].isin(ADULT_SOURCES)]
    truth = frame["label"] == "covid"
    parts = splits.patient_split(frame["group"], truth, seed=0)
    splits.assert_no_patient_overlap(frame["group"], parts)
    training, validation, test = (frame[parts == name] for name in ("train", "validation", "test"))
    granada = unique[unique["source"] == "covidgr"]

    composition = pd.crosstab(frame["source"], truth).rename(
        columns={False: "not_covid", True: "covid"}
    )
    payload: dict[str, Any] = {
        "images": {name: int((parts == name).sum()) for name in ("train", "validation", "test")},
        "patients": int(frame["group"].nunique()),
        "covid_share": float(truth.mean()),
        "by_source": {source: row.to_dict() for source, row in composition.iterrows()},
        "without_network": without_network(training, test),
        "views": {},
    }
    predictions = []
    for view in ("full", "frame", "centre"):
        internal_runs, external_runs, per_source_runs = [], [], []
        for seed in seeds:
            config = train.TrainConfig(
                architecture=architecture, epochs=epochs, view=view, seed=seed
            )
            model, _ = train.fit(
                data.pixels(training),
                (training["label"] == "covid").to_numpy(),
                data.pixels(validation),
                (validation["label"] == "covid").to_numpy(),
                config,
                device,
            )
            internal, scores = _evaluate(model, config, device, data, test)
            external, external_scores = _evaluate(model, config, device, data, granada)
            internal_runs.append(internal)
            external_runs.append(external)
            scored = test.assign(called=scores >= 0.5)
            per_source_runs.append(
                scored.groupby(["source", "label"])["called"].agg(["sum", "size"])
            )
            for where, rows, values in (
                ("test", test, scores),
                ("granada", granada, external_scores),
            ):
                predictions.append(
                    pd.DataFrame(
                        {
                            "image": rows["image"].to_numpy(),
                            "where": where,
                            "view": view,
                            "seed": seed,
                            "truth": (rows["label"] == "covid").to_numpy().astype(int),
                            "score": values,
                        }
                    )
                )
            if view == "full" and seed == seeds[0]:
                _save_model(models, "multisource", model, config)
            log(
                f"multisource {view:6s} seed {seed}: test AUC {internal['auc']:.3f} "
                f"sens {internal['sensitivity']:.3f} spec {internal['specificity']:.3f} | "
                f"Granada AUC {external['auc']:.3f} sens {external['sensitivity']:.3f} "
                f"spec {external['specificity']:.3f}"
            )
        pooled = sum(per_source_runs[1:], per_source_runs[0])
        payload["views"][view] = {
            "test": _aggregate(internal_runs),
            "granada": _aggregate(external_runs),
            "test_called_covid": {
                f"{source}/{label}": {
                    "n": int(row["size"]) // len(seeds),
                    "share": float(row["sum"] / row["size"]),
                }
                for (source, label), row in zip(
                    pooled.index.tolist(), pooled.to_dict("records"), strict=True
                )
            },
        }
    write_result(results, "multisource", payload)
    write_predictions(results, "multisource", pd.concat(predictions))
    return payload


# 3 ─────────────────────────────────────────────────────────────────────────────────────────


def read_folds(archive: Path, repetition: int) -> pd.DataFrame:
    """The authors' own split of Granada for one repetition: Name, Class, Set, Partition."""
    with zipfile.ZipFile(archive) as file:
        return pd.read_csv(io.BytesIO(file.read(f"5fcv{repetition}.csv")))


def samehospital(
    data: Data,
    results: Path,
    models: Path,
    device: torch.device,
    folds_archive: Path,
    log: Log = print,
    *,
    views: dict[str, tuple[int, ...]] | None = None,
    epochs: int = 12,
    architecture: str = "resnet18",
    image_size: int = 224,
    name: str = "samehospital",
) -> dict[str, Any]:
    """Five-fold cross-validation inside Granada, on the folds the authors published.

    ``views`` says which of the authors' five repetitions to run for each view. By default all
    three views (whole image, lungs blacked out, border blacked out) are run on all five: 25
    trainings each, on the same folds, so that the views can be compared like for like.
    """
    views = views or dict.fromkeys(train.VIEWS, (1, 2, 3, 4, 5))
    granada = data.manifest[data.manifest["source"] == "covidgr"].reset_index()
    position = dict(zip(granada["name"], granada.index, strict=True))
    row = dict(zip(granada["name"], granada["index"], strict=True))
    truth_of = dict(zip(granada["name"], (granada["label"] == "covid").astype(int), strict=True))
    severity_of = dict(zip(granada["name"], granada["severity"], strict=True))

    def pixels(names: list[str]) -> np.ndarray:
        if image_size > manifest_module.GREY_SIZE:
            return np.stack([data.large[position[item]] for item in names])
        return np.stack([data.grey[row[item]] for item in names])

    def labels(names: list[str]) -> np.ndarray:
        return np.array([truth_of[item] for item in names])

    payload: dict[str, Any] = {
        "architecture": architecture,
        "image_size": image_size,
        "epochs": epochs,
        "views": {},
    }
    tables = []
    for view, chosen in views.items():
        rows = []
        for repetition in chosen:
            folds = read_folds(folds_archive, repetition)
            for partition in sorted(folds["Partition"].unique()):
                part = folds[folds["Partition"] == partition]
                names = {
                    key: part.loc[part["Set"] == key, "Name"].tolist()
                    for key in ("train", "val", "test")
                }
                config = train.TrainConfig(
                    architecture=architecture,
                    image_size=image_size,
                    epochs=epochs,
                    view=view,
                    seed=repetition * 10 + int(partition[-1]),
                )
                model, _ = train.fit(
                    pixels(names["train"]),
                    labels(names["train"]),
                    pixels(names["val"]),
                    labels(names["val"]),
                    config,
                    device,
                )
                scores = train.predict(model, pixels(names["test"]), config, device)
                run = metrics.summary(labels(names["test"]), scores, seed=config.seed)
                rows.append(
                    pd.DataFrame(
                        {
                            "image": names["test"],
                            "view": view,
                            "repetition": repetition,
                            "partition": int(partition[-1]),
                            "truth": labels(names["test"]),
                            "severity": [severity_of[item] for item in names["test"]],
                            "score": scores,
                        }
                    )
                )
                if view == "full" and repetition == chosen[0] and partition == "partition0":
                    _save_model(models, name, model, config)
                log(
                    f"{name} {view:5s} repetition {repetition} fold {partition[-1]}: "
                    f"accuracy {run['accuracy']:.3f} AUC {run['auc']:.3f}"
                )
        tables.append(pd.concat(rows))
    write_predictions(results, name, pd.concat(tables))
    return summarise_samehospital(data, results, folds_archive, name=name, settings=payload)


def summarise_samehospital(
    data: Data,
    results: Path,
    folds_archive: Path,
    *,
    name: str = "samehospital",
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the result file of the Granada experiment from its saved predictions.

    Every number in the file is computed from ``results/predictions/<name>.csv``, so the two
    cannot disagree, and the summary can be recomputed without training anything.
    """
    table = pd.read_csv(results / "predictions" / f"{name}.csv")
    payload = dict(settings or {"architecture": "resnet18", "image_size": 224, "epochs": 12})
    payload["views"] = {
        view: cross_validation_summary(rows) for view, rows in table.groupby("view", sort=False)
    }
    granada = data.manifest[data.manifest["source"] == "covidgr"]
    payload["without_network"] = without_network_cross_validated(
        granada.set_index("name"), read_folds(folds_archive, 1)
    )
    write_result(results, name, payload)
    return payload


def without_network_cross_validated(granada: pd.DataFrame, folds: pd.DataFrame) -> dict[str, Any]:
    """The classifier without a network, cross-validated on one repetition of the authors' folds."""
    result = {}
    for name, flag in NUMBER_SETS.items():
        truth, scores = [], []
        for _, part in folds.groupby("Partition"):
            test = granada.loc[part.loc[part["Set"] == "test", "Name"]]
            training = granada.loc[part.loc[part["Set"] != "test", "Name"]]
            truth.append((test["label"] == "covid").to_numpy())
            scores.append(_numbers_scores(training, test, brightness=flag))
        result[name] = metrics.summary(np.concatenate(truth), np.concatenate(scores))
    return result


def cross_validation_summary(table: pd.DataFrame) -> dict[str, Any]:
    """Mean and spread over the single trainings, and the share found at each level of severity.

    ``table`` holds one row per tested image and repetition. Every image is tested once per
    repetition, so the shares are means over the repetitions, and their intervals are computed
    for the number of images, not for images times repetitions.
    """
    truth = table["truth"].to_numpy().astype(bool)
    right = (table["score"].to_numpy() >= 0.5) == truth
    repetitions = table["repetition"].nunique()
    runs: list[dict[str, Any]] = [
        metrics.summary(run["truth"].to_numpy(), run["score"].to_numpy())
        for _, run in table.groupby(["repetition", "partition"])
    ]

    def share(mask: np.ndarray) -> dict[str, Any]:
        images = int(mask.sum()) // repetitions
        value = float(right[mask].mean())
        interval = metrics.wilson_interval(round(value * images), images)
        return {"n": images, "share": value, "ci": list(interval)}

    def over_runs(key: str) -> list[float]:
        return [float(run[key]) for run in runs]

    def spread(key: str) -> float:
        return float(np.std(over_runs(key), ddof=1)) if len(runs) > 1 else 0.0

    result: dict[str, Any] = {
        "runs": len(runs),
        "accuracy_mean": float(np.mean(over_runs("accuracy"))),
        "accuracy_sd": spread("accuracy"),
        "auc_mean": float(np.mean(over_runs("auc"))),
        "auc_sd": spread("auc"),
        "sensitivity_mean": float(np.mean(over_runs("sensitivity"))),
        "specificity_mean": float(np.mean(over_runs("specificity"))),
        "found": share(truth),
        "cleared": share(~truth),
        "found_by_severity": {},
    }
    result["auc_by_severity"] = {}
    for level in SEVERITIES:
        mask = truth & (table["severity"] == level).to_numpy()
        if not mask.any():
            continue
        result["found_by_severity"][level] = share(mask)
        # How well these patients are told from the people without COVID-19, whatever the
        # threshold: the mean over the trainings.
        separation = []
        for _, run in table.groupby(["repetition", "partition"]):
            rows = run[(run["truth"] == 0) | (run["severity"] == level)]
            separation.append(metrics.auc(rows["truth"].to_numpy(), rows["score"].to_numpy()))
        result["auc_by_severity"][level] = float(np.nanmean(separation))
    return result
