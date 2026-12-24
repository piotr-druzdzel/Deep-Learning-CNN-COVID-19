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

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, VIOLET, GREY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#9c9c9c"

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


def lungs_hidden(results: Path, out: Path) -> Path:
    """Whole image against lungs blacked out, in three settings."""
    shortcut = _read(results, "shortcut")["views"]
    multisource = _read(results, "multisource")["views"]
    granada = _read(results, "samehospital")["views"]
    rows = [
        (
            "Classic setup, small CNN\nchildren against COVID-19 patients",
            shortcut["full"]["test"]["auc"]["mean"],
            shortcut["frame"]["test"]["auc"]["mean"],
        ),
        (
            "Five collections, ResNet-18\nadults, no children",
            multisource["full"]["test"]["auc"]["mean"],
            multisource["frame"]["test"]["auc"]["mean"],
        ),
        (
            "One hospital, ResNet-18\nGranada",
            granada["full"]["auc_mean"],
            granada["frame"]["auc_mean"],
        ),
    ]
    figure, axis = plt.subplots(figsize=(8.6, 4.1))
    figure.subplots_adjust(left=0.32, right=0.96, top=0.72, bottom=0.16)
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


# ── 2 ──────────────────────────────────────────────────────────────────────────────────────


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
    left.set_xlabel("People without COVID-19 who are called COVID-19")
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
        f"Five collections, no children: {payload['test']['sensitivity']['mean']:.0%} of the patients "
        f"found at home, {payload['granada']['sensitivity']['mean']:.0%} in a new hospital",
        "A pretrained ResNet-18 trained on five open collections, tested on patients held out "
        "from them and in Granada.",
    )
    return _save(figure, out, "more-data")


# ── 3 ──────────────────────────────────────────────────────────────────────────────────────


def same_hospital(results: Path, out: Path) -> Path:
    """The honest measurement: who is found, by how much pneumonia the X-ray shows."""
    whole = _read(results, "samehospital")["views"]["full"]
    rows = [
        (SEVERITY_NAMES[level], whole["found_by_severity"][level], ORANGE)
        for level in ("SEVERE", "MODERATE", "MILD", "NORMAL-PCR+")
    ]
    rows.append(("Without COVID-19", whole["cleared"], BLUE))
    figure, axis = plt.subplots(figsize=(8.8, 4.6))
    figure.subplots_adjust(left=0.34, right=0.95, top=0.78, bottom=0.12)
    positions = [5, 4, 3, 2, 0.4]
    for position, (_, group, colour) in zip(positions, rows, strict=True):
        low, high = group["ci"]
        axis.barh(position, group["share"], height=0.62, color=colour)
        axis.plot([low, high], [position, position], color=INK, linewidth=1.1)
        axis.text(
            0.02, position, f"{group['share']:.0%}", va="center", color="white", fontweight="bold"
        )
    axis.set_yticks(positions, [f"{name}  (n = {group['n']})" for name, group, _ in rows])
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
        f"Granada, cross-validated: accuracy {whole['accuracy_mean']:.0%}, AUC {whole['auc_mean']:.2f}. "
        "Means of 25 trainings; lines: 95% intervals.",
    )
    return _save(figure, out, "same-hospital")


# ── 4 ──────────────────────────────────────────────────────────────────────────────────────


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


def _example(
    table: pd.DataFrame, source: str, label: str, *, position: float = 0.5, **equal: object
) -> int:
    """The row of one example image, chosen by a rule and not by eye.

    The images of the group are sorted by file name, and the one at ``position`` is taken:
    0.5 is the middle one.
    """
    rows = table[(table["source"] == source) & (table["label"] == label)]
    for column, value in equal.items():
        rows = rows[rows[column] == value]
    rows = rows.sort_values("name")
    return int(rows.index[int(len(rows) * position)])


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
        (
            "A child with a normal X-ray, Guangzhou",
            _example(table, "kermany", "normal", official_split="test"),
        ),
        ("A patient with COVID-19, Hannover", _example(table, "hannover", "covid", view="PA")),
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
    """One X-ray from each of four collections. You can tell them apart without a medical degree.

    Only collections whose licence allows their images to be shown are used.
    """
    table = _unique(processed)
    grey = np.load(processed / "grey256.npy", mmap_mode="r")
    open_licence = table["licence"].isin(["CC BY 4.0", "CC BY 3.0", "Apache 2.0", "CC BY"])
    chosen = [
        (
            "Guangzhou\nchild, normal X-ray",
            _example(table, "kermany", "normal", official_split="test"),
        ),
        ("NIH, USA\nadult, no finding, before 2016", _example(table, "nih", "normal", view="PA")),
        (
            "Cohen collection\npatient with COVID-19",
            _example(table[open_licence], "cohen", "covid"),
        ),
        ("Hannover\npatient with COVID-19", _example(table, "hannover", "covid", view="AP")),
    ]
    figure, axes = plt.subplots(1, 4, figsize=(10.4, 3.9))
    figure.subplots_adjust(left=0.01, right=0.99, top=0.72, bottom=0.02, wspace=0.04)
    for axis, (title, index) in zip(axes, chosen, strict=True):
        _show(axis, np.array(grey[index]), title)
    _titles(
        figure,
        "Four collections, four kinds of picture",
        "Age, posture, cropping, contrast and equipment differ more between collections than between diagnoses.",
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
    """Grad-CAM: the network trained inside Granada, on four patients it was not trained on."""
    grey = np.load(processed / "grey256.npy", mmap_mode="r")
    figure, axes = plt.subplots(1, 4, figsize=(10.4, 3.95))
    figure.subplots_adjust(left=0.01, right=0.99, top=0.69, bottom=0.01, wspace=0.03)
    model, config = _load_trained(model_folder / "samehospital.pt")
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
    for axis, (level, who) in zip(axes, wanted, strict=True):
        rows = (
            held_out[held_out["severity"] == level] if level else held_out[held_out["truth"] == 0]
        )
        name = rows.sort_values("image")["image"].iloc[len(rows) // 2]
        index = int(row_of[name])
        pixels = train.resize(np.array(grey[index])[None], config.image_size)
        inputs = train.prepare(pixels, config)
        score = float(torch.sigmoid(model(inputs)).detach())
        heat = gradcam.grad_cam(model, models.last_convolution(model), inputs)[0]
        _show(axis, pixels[0].numpy(), f"{who}\nThe network: {score:.0%} COVID-19")
        axis.imshow(
            heat, cmap=HEAT, vmin=0, vmax=1, extent=(0, config.image_size, config.image_size, 0)
        )
    _titles(
        figure,
        "Where the network looks",
        "The network trained inside Granada, on four patients it was not trained on. Orange: the regions\n"
        "that pushed its answer towards COVID-19 (Grad-CAM). A hint, not a proof.",
        left=0.01,
    )
    return _save(figure, out, "where-it-looks")


def draw_all(results: Path, out: Path, processed: Path, model_folder: Path) -> list[Path]:
    _style()
    paths = [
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
