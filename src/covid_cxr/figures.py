"""Every figure of the README, drawn from ``results/`` (and, for the X-rays, from the data).

The charts that only need numbers can be redrawn anywhere. The three figures that show X-rays
need the downloaded data and the trained models, and are skipped when those are missing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from sklearn.metrics import roc_curve

from covid_cxr import gradcam, models, train
from covid_cxr.legacy import load_legacy_model

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, VIOLET, GREY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#9c9c9c"
LEGACY_FOLDER = Path("legacy/2020")

POPULATIONS = {
    "children_healthy": ("Healthy children, Guangzhou (the 2020 test set)", False),
    "children_pneumonia": ("Children with pneumonia, Guangzhou", False),
    "adults_healthy_usa": ("Healthy adults, USA, before the pandemic", False),
    "adults_findings_usa": ("Adults with other findings, USA, before the pandemic", False),
    "adults_other_pneumonia": ("Adults with another pneumonia, world-wide", False),
    "adults_negative_granada": ("Adults without COVID-19, Granada", False),
    "adults_covid_granada": ("Adults with COVID-19, Granada", True),
    "adults_covid_world": ("Adults with COVID-19, world-wide*", True),
}
SEVERITY_NAMES = {
    "NORMAL-PCR+": "X-ray looks normal",
    "MILD": "Mild",
    "MODERATE": "Moderate",
    "SEVERE": "Severe",
}
HEAT = LinearSegmentedColormap.from_list(
    "heat", [(0.96, 0.45, 0.19, 0.0), (0.96, 0.45, 0.19, 0.85)]
)


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 170,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": AXIS,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "legend.frameon": False,
        }
    )


def _read(results: Path, name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((results / f"{name}.json").read_text(encoding="utf-8"))
    return data


def _titles(figure: Figure, title: str, subtitle: str, *, left: float = 0.02) -> None:
    """A title that states the finding and a subtitle that says what is shown."""
    height = figure.get_figheight()
    figure.text(left, 1 - 0.12 / height, title, fontsize=13, fontweight="bold", va="top", ha="left")
    figure.text(left, 1 - 0.42 / height, subtitle, fontsize=9.5, color=MUTED, va="top", ha="left")


def _save(figure: Figure, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    figure.savefig(path, facecolor="white")
    plt.close(figure)
    return path


def _percent_axis(axis: Axes, *, low: float = 0.0) -> None:
    axis.set_xlim(low, 1.0)
    ticks = np.arange(low, 1.01, 0.25 if low == 0 else 0.1)
    axis.set_xticks(ticks, [f"{tick:.0%}" for tick in ticks])
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


# ── 1 ──────────────────────────────────────────────────────────────────────────────────────


def called_covid(results: Path, out: Path) -> Path:
    """The headline: what the 2020 network calls COVID-19, population by population."""
    groups = _read(results, "legacy")["called_covid"]
    keys = [key for key in POPULATIONS if key in groups]
    figure, axis = plt.subplots(figsize=(9.6, 5.3))
    figure.subplots_adjust(left=0.5, right=0.96, top=0.78, bottom=0.11)
    positions = np.arange(len(keys))[::-1]
    for position, key in zip(positions, keys, strict=True):
        group, (_, has_covid) = groups[key], POPULATIONS[key]
        axis.barh(position, group["share"], height=0.62, color=ORANGE if has_covid else BLUE)
        low, high = group["ci"]
        axis.plot([low, high], [position, position], color=INK, linewidth=1.1)
        inside = group["share"] > 0.55
        axis.text(
            low - 0.015 if inside else high + 0.015,
            position,
            f"{group['share']:.0%}",
            va="center",
            ha="right" if inside else "left",
            color="white" if inside else INK,
            fontweight="bold",
        )
    axis.set_yticks(
        positions, [f"{POPULATIONS[key][0]}  (n = {groups[key]['n']:,})" for key in keys]
    )
    _percent_axis(axis)
    axis.spines["left"].set_visible(False)
    axis.set_xlabel("Share of the X-rays that the 2020 network calls COVID-19")
    handles = [
        Rectangle((0, 0), 1, 1, color=BLUE, label="People without COVID-19"),
        Rectangle((0, 0), 1, 1, color=ORANGE, label="People with COVID-19"),
    ]
    axis.legend(
        handles=handles, loc="lower left", bbox_to_anchor=(-1.07, 1.01), ncols=2, fontsize=9.5
    )
    _titles(
        figure,
        "The 2020 network calls nine in ten adults COVID-19, with or without the disease",
        "It separates children from adults. In June 2020 every healthy person in its data was "
        "a child, and every patient an adult.",
    )
    figure.text(
        0.02,
        0.015,
        "Lines: 95% confidence intervals.  * Some of these X-rays may have been in its training data.",
        fontsize=8.5,
        color=MUTED,
    )
    return _save(figure, out, "called-covid")


# ── 2 ──────────────────────────────────────────────────────────────────────────────────────


def history_2020(out: Path) -> Path:
    """The training log of the model that is kept in the repository."""
    history = pd.read_csv(LEGACY_FOLDER / "CNN_Model_History_21-Jun-2020_1619.csv")
    epochs = np.arange(1, len(history) + 1)
    figure, axis = plt.subplots(figsize=(7.6, 3.9))
    figure.subplots_adjust(left=0.09, right=0.8, top=0.76, bottom=0.14)
    axis.plot(epochs, history["accuracy"], color=GREY, linewidth=2)
    axis.plot(epochs, history["val_accuracy"], color=INK, linewidth=2)
    last = len(history)
    best = float(history["val_accuracy"].max())
    axis.text(
        last + 1.5, history["accuracy"].iloc[-1] + 0.004, "Training", color=MUTED, va="center"
    )
    axis.text(
        last + 1.5,
        history["val_accuracy"].iloc[-1] - 0.006,
        "Validation",
        va="center",
        fontweight="bold",
    )
    axis.set_ylim(0.85, 1.0)
    axis.set_yticks([0.85, 0.9, 0.95, 1.0], ["85%", "90%", "95%", "100%"])
    axis.tick_params(axis="y", colors=MUTED)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_xlabel("Epoch")
    axis.set_xlim(1, last)
    _titles(
        figure,
        f"June 2020: validation accuracy reaches {best:.0%}",
        "The original training log. The validation images were also the test set, and they "
        "decided when to stop.",
    )
    return _save(figure, out, "history-2020")


# ── 3 ──────────────────────────────────────────────────────────────────────────────────────


def lungs_hidden(results: Path, out: Path) -> Path:
    """Whole image against lungs blacked out, in three settings."""
    shortcut = _read(results, "shortcut")["views"]
    multisource = _read(results, "multisource")["views"]
    granada = _read(results, "samehospital")["views"]
    rows = [
        (
            "The 2020 recipe\nchildren against adults",
            shortcut["full"]["test"]["auc"]["mean"],
            shortcut["frame"]["test"]["auc"]["mean"],
        ),
        (
            "More data, modern network\nfive collections, no children",
            multisource["full"]["test"]["auc"]["mean"],
            multisource["frame"]["test"]["auc"]["mean"],
        ),
        (
            "One hospital, one machine\nGranada",
            granada["full"]["auc_mean"],
            granada["frame"]["auc_mean"],
        ),
    ]
    figure, axis = plt.subplots(figsize=(8.6, 4.1))
    figure.subplots_adjust(left=0.29, right=0.96, top=0.72, bottom=0.16)
    for position, (_, whole, hidden) in zip((2, 1, 0), rows, strict=True):
        axis.plot([hidden, whole], [position, position], color=AXIS, linewidth=2.5, zorder=1)
        axis.scatter([whole], [position], s=95, color=INK, zorder=3)
        axis.scatter([hidden], [position], s=95, color=VIOLET, zorder=3)
        axis.text(whole, position + 0.24, f"{whole:.2f}", ha="center", fontsize=9.5)
        axis.text(hidden, position - 0.36, f"{hidden:.2f}", ha="center", fontsize=9.5)
    axis.axvline(0.5, color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
    axis.text(0.505, 2.55, "coin toss", color=MUTED, fontsize=9, va="center")
    axis.set_yticks((2, 1, 0), [row[0] for row in rows])
    axis.set_ylim(-0.6, 2.75)
    axis.set_xlim(0.45, 1.02)
    axis.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines["left"].set_visible(False)
    axis.set_xlabel("AUC on held-out images (1.0 = perfect)")
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=INK,
            markersize=8,
            label="Network sees the whole X-ray",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=VIOLET,
            markersize=8,
            label="Lungs blacked out, only the border is left",
        ),
    ]
    axis.legend(
        handles=handles, loc="lower left", bbox_to_anchor=(-0.42, 1.0), ncols=2, fontsize=9.5
    )
    _titles(
        figure,
        "Black out the lungs, and the networks hardly notice",
        "Where the classes come from different places, the border of the picture tells them apart.",
    )
    return _save(figure, out, "lungs-hidden")


# ── 4 ──────────────────────────────────────────────────────────────────────────────────────


def more_data(results: Path, out: Path) -> Path:
    """The larger adult-only dataset: tested at home, and in a hospital it has never seen."""
    payload = _read(results, "multisource")["views"]["full"]
    predictions = pd.read_csv(results / "predictions" / "multisource.csv")
    first = predictions[
        (predictions["view"] == "full") & (predictions["seed"] == predictions["seed"].min())
    ]
    figure, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.5), width_ratios=[1, 1.15])
    figure.subplots_adjust(left=0.07, right=0.97, top=0.74, bottom=0.14, wspace=0.62)

    for where, colour, name in (("test", GREY, "Its own test set"), ("granada", AQUA, "Granada")):
        rows = first[first["where"] == where]
        false_rate, true_rate, _ = roc_curve(rows["truth"], rows["score"])
        value = payload[where]["auc"]["mean"]
        left.plot(
            false_rate, true_rate, color=colour, linewidth=2.2, label=f"{name}: AUC {value:.2f}"
        )
    left.plot([0, 1], [0, 1], color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
    left.legend(loc="lower right", fontsize=9, handlelength=1.4, borderaxespad=0.6)
    left.set_xlabel("Healthy people called COVID-19")
    left.set_ylabel("COVID-19 patients found")
    left.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    left.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    left.tick_params(axis="y", colors=MUTED)
    left.set_aspect("equal")
    left.grid(color=GRID, linewidth=0.8)
    left.set_axisbelow(True)

    labels = ["COVID-19 patients found", "People without COVID-19 cleared"]
    for index, key in enumerate(("sensitivity", "specificity")):
        base = 1 - index
        for offset, where, colour in ((0.19, "test", GREY), (-0.19, "granada", AQUA)):
            value = payload[where][key]["mean"]
            right.barh(base + offset, value, height=0.34, color=colour)
            right.text(value + 0.015, base + offset, f"{value:.0%}", va="center", fontweight="bold")
    right.set_yticks([1, 0], labels)
    _percent_axis(right)
    right.set_xlim(0, 1.12)
    right.spines["left"].set_visible(False)
    handles = [
        Rectangle((0, 0), 1, 1, color=GREY, label="Its own test set"),
        Rectangle((0, 0), 1, 1, color=AQUA, label="Granada"),
    ]
    right.legend(
        handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncols=2, fontsize=9.5
    )
    _titles(
        figure,
        f"Three times the data, no children: {payload['test']['sensitivity']['mean']:.0%} of the patients "
        f"found at home, {payload['granada']['sensitivity']['mean']:.0%} in a new hospital",
        "A pretrained ResNet-18 trained on five open collections, tested on patients held out "
        "from them and in Granada.",
    )
    return _save(figure, out, "more-data")


# ── 5 ──────────────────────────────────────────────────────────────────────────────────────


def same_hospital(results: Path, out: Path) -> Path:
    """The honest measurement: who is found, by how sick they are, with and without the lungs."""
    views = _read(results, "samehospital")["views"]
    whole, border = views["full"], views["frame"]
    rows = [
        (
            SEVERITY_NAMES[level],
            whole["found_by_severity"][level],
            border["found_by_severity"][level],
            ORANGE,
        )
        for level in ("SEVERE", "MODERATE", "MILD", "NORMAL-PCR+")
    ]
    rows.append(("Without COVID-19", whole["cleared"], border["cleared"], BLUE))
    figure, axis = plt.subplots(figsize=(8.8, 4.6))
    figure.subplots_adjust(left=0.34, right=0.95, top=0.78, bottom=0.12)
    positions = [5, 4, 3, 2, 0.4]
    for position, (_, seen, hidden, colour) in zip(positions, rows, strict=True):
        low, high = seen["ci"]
        axis.barh(position, seen["share"], height=0.62, color=colour)
        axis.plot([low, high], [position, position], color=INK, linewidth=1.1)
        axis.text(
            0.02, position, f"{seen['share']:.0%}", va="center", color="white", fontweight="bold"
        )
        axis.scatter(
            [hidden["share"]],
            [position],
            s=70,
            color="white",
            edgecolor=INK,
            linewidth=1.6,
            zorder=4,
        )
    axis.set_yticks(positions, [f"{name}  (n = {seen['patients']})" for name, seen, _, _ in rows])
    axis.text(
        -0.52,
        5.75,
        "With COVID-19, pneumonia on the X-ray rated",
        fontsize=9.5,
        color=MUTED,
        transform=axis.get_yaxis_transform(),
    )
    _percent_axis(axis)
    axis.set_ylim(-0.2, 6.1)
    axis.spines["left"].set_visible(False)
    axis.set_xlabel("Share that the network gets right")
    _titles(
        figure,
        "Inside one hospital: severe cases are found, early ones are missed",
        "Bars: the network sees the whole X-ray. Circles: the same training with the lungs "
        "blacked out. Lines: 95% intervals.",
    )
    return _save(figure, out, "same-hospital")


# ── 6 ──────────────────────────────────────────────────────────────────────────────────────


def sources(processed: Path, out: Path) -> Path:
    """Which collection contributes which class: the confounding, at a glance."""
    table = pd.read_parquet(processed / "manifest.parquet")
    table = table[table["duplicate_of"].isna()]
    names = {
        "kermany": "Guangzhou, children",
        "nih": "NIH, USA, before the pandemic",
        "cohen": "Cohen collection, world-wide",
        "hannover": "Hannover",
        "actualmed": "Actualmed, Spain",
        "figure1": "Figure 1",
        "covidgr": "Granada",
    }
    figure, axis = plt.subplots(figsize=(8.6, 4.6))
    figure.subplots_adjust(left=0.3, right=0.95, top=0.76, bottom=0.13)
    positions = np.arange(len(names))[::-1]
    for position, key in zip(positions, names, strict=True):
        rows = table[table["source"] == key]
        with_covid, without = (
            int((rows["label"] == "covid").sum()),
            int((rows["label"] != "covid").sum()),
        )
        for offset, value, colour in ((0.19, without, BLUE), (-0.19, with_covid, ORANGE)):
            axis.barh(position + offset, max(value, 0), height=0.34, color=colour)
            axis.text(value + 60, position + offset, f"{value:,}", va="center", fontsize=9)
    axis.set_yticks(positions, list(names.values()))
    axis.set_xlim(0, 6600)
    axis.xaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    axis.set_xlabel("X-rays")
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines["left"].set_visible(False)
    handles = [
        Rectangle((0, 0), 1, 1, color=BLUE, label="Without COVID-19"),
        Rectangle((0, 0), 1, 1, color=ORANGE, label="With COVID-19"),
    ]
    axis.legend(
        handles=handles, loc="lower left", bbox_to_anchor=(-0.46, 1.0), ncols=2, fontsize=9.5
    )
    _titles(
        figure,
        "In open COVID-19 data, the collection gives away the answer",
        "Most collections hold one class, or nearly. Only Granada has both in equal numbers, from one machine.",
    )
    return _save(figure, out, "sources")


# ── figures with X-rays ────────────────────────────────────────────────────────────────────


def _unique(processed: Path) -> pd.DataFrame:
    table = pd.read_parquet(processed / "manifest.parquet").reset_index(drop=True)
    return table[table["duplicate_of"].isna()]


def _pick(table: pd.DataFrame, source: str, label: str, seed: int, **equal: object) -> int:
    rows = table[(table["source"] == source) & (table["label"] == label)]
    for column, value in equal.items():
        rows = rows[rows[column] == value]
    return int(np.random.default_rng(seed).choice(rows.index.to_numpy()))


def _show(axis: Axes, image: np.ndarray, title: str = "") -> None:
    axis.imshow(image, cmap="gray", vmin=0, vmax=255)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    if title:
        axis.set_title(title, fontsize=9, fontweight="normal", loc="left")


def what_the_network_sees(processed: Path, out: Path) -> Path:
    """One child and one adult: whole, with the lungs blacked out, and the other way round."""
    table = _unique(processed)
    grey = np.load(processed / "grey256.npy", mmap_mode="r")
    chosen = [
        ("A healthy child, Guangzhou", _pick(table, "kermany", "normal", 5, official_split="test")),
        ("An adult with COVID-19, Hannover", _pick(table, "hannover", "covid", 4, view="PA")),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(7.6, 6.0))
    figure.subplots_adjust(left=0.02, right=0.98, top=0.82, bottom=0.02, wspace=0.04, hspace=0.3)
    columns = ("Whole X-ray", "Lungs blacked out", "Border blacked out")
    for row, (who, index) in enumerate(chosen):
        tensor = torch.from_numpy(np.array(grey[index])).float().div(255)[None, None]
        for column, view in enumerate(("full", "frame", "centre")):
            image = (train.apply_view(tensor, view)[0, 0].numpy() * 255).astype(np.uint8)
            _show(
                axes[row, column],
                image,
                f"{who}\n{columns[column]}" if column == 0 else columns[column],
            )
    _titles(
        figure,
        "What each network was allowed to see",
        "The same training, three times: on whole X-rays, on the border alone, and on the middle alone.",
    )
    return _save(figure, out, "what-the-network-sees")


def samples(processed: Path, out: Path) -> Path:
    """One X-ray from each of five collections. You can tell them apart without a medical degree."""
    table = _unique(processed)
    grey = np.load(processed / "grey256.npy", mmap_mode="r")
    open_licence = table["licence"].isin(["CC BY 4.0", "CC BY 3.0", "Apache 2.0", "CC BY"])
    world = table[(table["source"] == "cohen") & (table["label"] == "covid") & open_licence]
    chosen = [
        ("Guangzhou\nhealthy child", _pick(table, "kermany", "normal", 11, official_split="test")),
        ("NIH, USA\nhealthy adult, before 2016", _pick(table, "nih", "normal", 2, view="PA")),
        (
            "Cohen collection\nadult with COVID-19",
            int(np.random.default_rng(1).choice(world.index.to_numpy())),
        ),
        ("Hannover\nadult with COVID-19", _pick(table, "hannover", "covid", 3, view="AP")),
        ("Granada\nadult with COVID-19", _pick(table, "covidgr", "covid", 6, severity="MODERATE")),
    ]
    figure, axes = plt.subplots(1, 5, figsize=(11.5, 3.5))
    figure.subplots_adjust(left=0.01, right=0.99, top=0.7, bottom=0.02, wspace=0.04)
    for axis, (title, index) in zip(axes, chosen, strict=True):
        _show(axis, np.array(grey[index]), title)
    _titles(
        figure,
        "Five collections, five kinds of picture",
        "Age, posture, cropping, contrast and hospital equipment differ more between collections than between diagnoses.",
        left=0.01,
    )
    return _save(figure, out, "samples")


def _load_trained(path: Path) -> tuple[torch.nn.Module, train.TrainConfig]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = train.TrainConfig(**saved["config"])
    model = models.build(config.architecture, pretrained=False)
    model.load_state_dict(saved["state"])
    return model.eval(), config


def where_it_looks(processed: Path, results: Path, model_folder: Path, out: Path) -> Path:
    """Grad-CAM: the 2020 network on four people, the Granada network on four of its patients."""
    table = _unique(processed)
    grey = np.load(processed / "grey256.npy", mmap_mode="r")
    legacy_pixels = np.load(processed / "legacy150.npy", mmap_mode="r")
    figure, axes = plt.subplots(2, 4, figsize=(10.4, 7.0))
    figure.subplots_adjust(left=0.01, right=0.99, top=0.8, bottom=0.01, wspace=0.03, hspace=0.36)

    old = load_legacy_model(LEGACY_FOLDER / "CNN_Model_21-Jun-2020_1619.h5")
    people = [
        ("Healthy child", _pick(table, "kermany", "normal", 5, official_split="test")),
        ("Healthy adult, USA", _pick(table, "nih", "normal", 2, view="PA")),
        ("Healthy adult, USA", _pick(table, "nih", "normal", 8, view="PA")),
        ("Adult with COVID-19, Hannover", _pick(table, "hannover", "covid", 4, view="PA")),
    ]
    for axis, (who, index) in zip(axes[0], people, strict=True):
        inputs = (
            torch.from_numpy(np.array(legacy_pixels[index])).permute(2, 0, 1)[None].float() / 255
        )
        normal = float(torch.sigmoid(old(inputs)))
        heat = gradcam.grad_cam(old, models.last_convolution(old), inputs, towards=-1.0)[0]
        _show(
            axis,
            np.array(legacy_pixels[index]).mean(axis=2),
            f"{who}\n2020 network: {1 - normal:.0%} COVID-19",
        )
        axis.imshow(heat, cmap=HEAT, vmin=0, vmax=1, extent=(0, 150, 150, 0))

    new, config = _load_trained(model_folder / "samehospital.pt")
    predictions = pd.read_csv(results / "predictions" / "samehospital.csv")
    held_out = predictions[
        (predictions["view"] == "full")
        & (predictions["repetition"] == 1)
        & (predictions["partition"] == 0)
    ]
    everything = pd.read_parquet(processed / "manifest.parquet").reset_index(drop=True)
    granada = everything[everything["source"] == "covidgr"]
    row_of = dict(zip(granada["name"], granada.index, strict=True))
    wanted = [
        ("SEVERE", "Severe COVID-19"),
        ("MODERATE", "Moderate COVID-19"),
        ("NORMAL-PCR+", "COVID-19, X-ray looks normal"),
        (None, "Without COVID-19"),
    ]
    for axis, (level, who) in zip(axes[1], wanted, strict=True):
        rows = (
            held_out[held_out["severity"] == level] if level else held_out[held_out["truth"] == 0]
        )
        name = rows.sort_values("image")["image"].iloc[len(rows) // 2]
        index = int(row_of[name])
        pixels = train.resize(np.array(grey[index])[None], config.image_size)
        inputs = train.prepare(pixels, config)
        score = float(torch.sigmoid(new(inputs)))
        heat = gradcam.grad_cam(new, models.last_convolution(new), inputs)[0]
        _show(axis, pixels[0].numpy(), f"{who}\nGranada network: {score:.0%} COVID-19")
        axis.imshow(
            heat, cmap=HEAT, vmin=0, vmax=1, extent=(0, config.image_size, config.image_size, 0)
        )
    figure.text(0.01, 0.885, "The network of 2020", fontsize=10.5, fontweight="bold")
    figure.text(
        0.01,
        0.445,
        "The network trained inside Granada, shown patients it was not trained on",
        fontsize=10.5,
        fontweight="bold",
    )
    _titles(
        figure,
        "Where the networks look",
        "Orange: the regions that pushed the answer towards COVID-19 (Grad-CAM). A hint, not a proof.",
        left=0.01,
    )
    return _save(figure, out, "where-it-looks")


def draw_all(results: Path, out: Path, processed: Path, model_folder: Path) -> list[Path]:
    _style()
    paths = [
        called_covid(results, out),
        history_2020(out),
        lungs_hidden(results, out),
        more_data(results, out),
        same_hospital(results, out),
    ]
    if (processed / "manifest.parquet").is_file():
        paths += [
            sources(processed, out),
            what_the_network_sees(processed, out),
            samples(processed, out),
        ]
        if (model_folder / "samehospital.pt").is_file():
            paths.append(where_it_looks(processed, results, model_folder, out))
    return paths
