"""The four experiments. Each writes its numbers to ``results/`` as JSON and its per-image
predictions as CSV, so that every figure and every number of the README can be traced.

1. ``legacy``       the network saved in June 2020, asked about images it has never seen
2. ``shortcut``     the 2020 recipe again, once with the lungs blacked out
3. ``multisource``  three times more data, no children, a modern pretrained network
4. ``samehospital`` both classes from one hospital and one machine: the honest measurement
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
from covid_cxr.legacy import load_legacy_model, predict_covid

LEGACY_WEIGHTS = Path("legacy/2020/CNN_Model_21-Jun-2020_1619.h5")
ADULT_SOURCES = ("cohen", "hannover", "figure1", "actualmed", "nih")
SEVERITIES = ("NORMAL-PCR+", "MILD", "MODERATE", "SEVERE")
Log = Callable[[str], None]


@dataclass
class Data:
    """The manifest and the pixel arrays; row ``i`` of the manifest is image ``i`` of the arrays."""

    manifest: pd.DataFrame
    grey: np.ndarray
    legacy: np.ndarray
    large: np.ndarray  # the Granada images at 512 x 512, in manifest order

    @classmethod
    def load(cls, processed: Path) -> Data:
        return cls(
            manifest=manifest_module.load(processed),
            grey=np.load(processed / "grey256.npy", mmap_mode="r"),
            legacy=np.load(processed / "legacy150.npy", mmap_mode="r"),
            large=np.load(processed / "covidgr512.npy", mmap_mode="r"),
        )

    @property
    def unique(self) -> pd.DataFrame:
        """Every image once: copies of an image already seen are left out."""
        return self.manifest[self.manifest["duplicate_of"].isna()]

    def pixels(self, rows: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.grey[rows.index.to_numpy()])


def population(frame: pd.DataFrame) -> pd.Series:
    """Who is on each image, as a short key. The keys order the charts."""
    source, label = frame["source"], frame["label"]
    keys = pd.Series(None, index=frame.index, dtype="object")
    rules: list[tuple[str, pd.Series]] = [
        ("children_healthy", (source == "kermany") & (label == "normal")),
        ("children_pneumonia", (source == "kermany") & (label == "pneumonia")),
        ("adults_healthy_usa", (source == "nih") & (label == "normal")),
        ("adults_findings_usa", (source == "nih") & (label != "normal")),
        ("adults_negative_granada", (source == "covidgr") & (label == "normal")),
        ("adults_covid_granada", (source == "covidgr") & (label == "covid")),
        ("adults_healthy_spain", (source == "actualmed") & (label == "normal")),
        ("adults_other_pneumonia", (source == "cohen") & label.isin(["pneumonia", "other"])),
        ("adults_covid_hannover", (source == "hannover") & (label == "covid")),
        ("adults_covid_world", (source == "cohen") & (label == "covid")),
    ]
    for key, mask in rules:
        keys[mask] = key
    return keys


def _share(flags: np.ndarray) -> dict[str, Any]:
    count, total = int(np.sum(flags)), len(flags)
    if total == 0:
        return {"n": 0, "called_covid": 0, "share": None, "ci": None}
    return {
        "n": total,
        "called_covid": count,
        "share": count / total,
        "ci": list(metrics.wilson_interval(count, total)),
    }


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


def legacy(data: Data, results: Path, device: torch.device, log: Log = print) -> dict[str, Any]:
    """Ask the network saved in June 2020 about every image, and count what it calls COVID-19."""
    model = load_legacy_model(LEGACY_WEIGHTS)
    frame = data.unique.copy()
    frame["score"] = predict_covid(model, np.asarray(data.legacy[frame.index.to_numpy()]), device)
    frame["called_covid"] = frame["score"] >= 0.5
    frame["population"] = population(frame)
    # The 2020 model was trained on the training folder of the children's collection.
    seen_in_2020 = (frame["source"] == "kermany") & (frame["official_split"] != "test")
    fresh = frame[~(seen_in_2020 & (frame["label"] == "normal"))]

    groups = {
        key: _share(group["called_covid"].to_numpy())
        for key, group in fresh.groupby("population", sort=False)
    }
    children = fresh[fresh["population"] == "children_healthy"]
    world = fresh[fresh["population"] == "adults_covid_world"]
    later = world[world["in_2020_snapshot"] == False]  # noqa: E712  (a nullable column)
    granada = fresh[fresh["source"] == "covidgr"]
    usa = fresh[fresh["population"] == "adults_healthy_usa"]

    def versus(negatives: pd.DataFrame, positives: pd.DataFrame) -> dict[str, Any]:
        both = pd.concat([negatives, positives])
        return metrics.summary((both["label"] == "covid").to_numpy(), both["score"].to_numpy())

    payload: dict[str, Any] = {
        "weights": str(LEGACY_WEIGHTS),
        "called_covid": groups,
        "covid_added_after_training": _share(later["called_covid"].to_numpy()),
        "by_severity_granada": {
            level: _share(granada.loc[granada["severity"] == level, "called_covid"].to_numpy())
            for level in SEVERITIES
        },
        "test_as_in_2020": versus(children, world),
        "healthy_adults_vs_covid": versus(usa, world),
        "same_hospital": versus(
            granada[granada["label"] == "normal"], granada[granada["label"] == "covid"]
        ),
    }
    write_result(results, "legacy", payload)
    write_predictions(
        results,
        "legacy",
        fresh[["image", "population", "label", "score"]].dropna(subset="population"),
    )
    as_2020, same = payload["test_as_in_2020"], payload["same_hospital"]
    log(f"legacy: accuracy as tested in 2020 {as_2020['accuracy']:.3f}, AUC {as_2020['auc']:.3f}")
    log(f"legacy: same hospital AUC {same['auc']:.3f}, specificity {same['specificity']:.3f}")
    return payload


# 2 ─────────────────────────────────────────────────────────────────────────────────────────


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
    """Train the 2020 network on 2020-style data: on whole images, and with the lungs hidden."""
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
                architecture="cnn2020",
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
    payload["pixel_statistics_only"] = _statistics_baseline(training, test)
    write_result(results, "shortcut", payload)
    write_predictions(results, "shortcut", pd.concat(predictions))
    return payload


def _file_statistics(rows: pd.DataFrame) -> np.ndarray:
    """Six numbers about a file: width, height, their ratio, brightness, contrast, colour."""
    return np.column_stack(
        [
            np.log(rows["width"]),
            np.log(rows["height"]),
            rows["width"] / rows["height"],
            rows["mean"],
            rows["std"],
            rows["colour"].astype(float),
        ]
    )


def _statistics_scores(training: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(_file_statistics(training), (training["label"] == "covid").to_numpy())
    scores: np.ndarray = model.predict_proba(_file_statistics(test))[:, 1]
    return scores


def _statistics_baseline(training: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """A classifier that never sees the picture: only its size, shape, brightness and contrast.

    If this works, the classes can be told apart by how their files were made.
    """
    scores = _statistics_scores(training, test)
    return metrics.summary((test["label"] == "covid").to_numpy(), scores)


# 3 ─────────────────────────────────────────────────────────────────────────────────────────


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
        "pixel_statistics_only": _statistics_baseline(training, test),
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


# 4 ─────────────────────────────────────────────────────────────────────────────────────────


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

    ``views`` says which of the authors' five repetitions to run for each view. By default the
    whole image is run on all five (25 trainings), and the two controls, lungs blacked out and
    border blacked out, on the first.
    """
    views = views or {"full": (1, 2, 3, 4, 5), "frame": (1,), "centre": (1,)}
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
        table = pd.concat(rows)
        tables.append(table)
        payload["views"][view] = cross_validation_summary(table)
    payload["pixel_statistics_only"] = _statistics_cross_validated(
        granada.set_index("name"), read_folds(folds_archive, 1)
    )
    write_result(results, name, payload)
    write_predictions(results, name, pd.concat(tables))
    return payload


def _statistics_cross_validated(granada: pd.DataFrame, folds: pd.DataFrame) -> dict[str, Any]:
    """The file-statistics classifier, cross-validated on one repetition of the authors' folds."""
    truth, scores = [], []
    for _, part in folds.groupby("Partition"):
        test = granada.loc[part.loc[part["Set"] == "test", "Name"]]
        training = granada.loc[part.loc[part["Set"] != "test", "Name"]]
        truth.append((test["label"] == "covid").to_numpy())
        scores.append(_statistics_scores(training, test))
    return metrics.summary(np.concatenate(truth), np.concatenate(scores))


def cross_validation_summary(table: pd.DataFrame) -> dict[str, Any]:
    """Mean and spread over the single trainings, and the share found at each level of severity.

    ``table`` holds one row per tested image and repetition. Every patient is tested once per
    repetition, so the shares are means over the repetitions, and their intervals are computed
    for the number of patients, not for patients times repetitions.
    """
    truth = table["truth"].to_numpy().astype(bool)
    right = (table["score"].to_numpy() >= 0.5) == truth
    repetitions = table["repetition"].nunique()
    runs: list[dict[str, Any]] = [
        metrics.summary(run["truth"].to_numpy(), run["score"].to_numpy())
        for _, run in table.groupby(["repetition", "partition"])
    ]

    def share(mask: np.ndarray) -> dict[str, Any]:
        patients = int(mask.sum()) // repetitions
        value = float(right[mask].mean())
        interval = metrics.wilson_interval(round(value * patients), patients)
        return {"patients": patients, "share": value, "ci": list(interval)}

    def over_runs(key: str) -> list[float]:
        return [float(run[key]) for run in runs]

    result: dict[str, Any] = {
        "runs": len(runs),
        "accuracy_mean": float(np.mean(over_runs("accuracy"))),
        "accuracy_sd": float(np.std(over_runs("accuracy"), ddof=1)),
        "auc_mean": float(np.mean(over_runs("auc"))),
        "auc_sd": float(np.std(over_runs("auc"), ddof=1)),
        "sensitivity_mean": float(np.mean(over_runs("sensitivity"))),
        "specificity_mean": float(np.mean(over_runs("specificity"))),
        "found": share(truth),
        "cleared": share(~truth),
        "found_by_severity": {},
    }
    for level in SEVERITIES:
        mask = truth & (table["severity"] == level).to_numpy()
        if mask.any():
            result["found_by_severity"][level] = share(mask)
    return result
