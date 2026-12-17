#!/usr/bin/env python
# step 07: the figures
# usage: python scripts/07_make_figures.py
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from weights import CACHE

sns.set_theme(
    style="ticks",
    context="paper",
    font_scale=1.18,
    rc={
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 100,
        "pdf.fonttype": 42,
        "axes.labelcolor": "#173344",
        "text.color": "#173344",
        "axes.titleweight": "bold",
    },
)
colors = ["#246A89", "#CD4C32", "#12836C", "#765596"]
names = ["Mock", "ZIKV", "HEK293T"]


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(
            "figures/" + name + "." + ext,
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


################## figure 1, example images ##################
df = pd.read_table("results/volumes.tsv")
fig, axes = plt.subplots(3, 4, figsize=(9.8, 7.5), layout="constrained")
for i, key in enumerate(names):
    sample = key + "_0_t0"
    with np.load(CACHE / (sample + ".npz")) as tile:
        phase = tile["phase"][7]
        real = tile["real"].max(0)
    pred = np.load(CACHE / (sample + ".npy")).max(0)
    for j, img in enumerate([phase, real, pred, pred]):
        ax = axes[i, j]
        a, b = np.percentile([phase, real, real, pred][j], [0.5, 99.8])
        ax.imshow(img, cmap="gray" if not j else "magma", vmin=a, vmax=b)
        ax.set(xticks=[], yticks=[])
        if i == 0:
            ax.set_title(
                [
                    "Phase  ·  midplane",
                    "Measured  ·  MIP",
                    "Virtual  ·  shared scale",
                    "Virtual  ·  own scale",
                ][j]
            )
        if j == 0:
            ax.set_ylabel(
                ["A549  /  Mock", "A549  /  ZIKV", "HEK293T"][i], weight="bold"
            )
        # scale bar
        ax.plot([295, 362], [360, 360], color="white", lw=2.2, solid_capstyle="butt")
        if i == j == 0:
            ax.text(328, 345, "10 µm", color="white", ha="center")
save(fig, "01_fields")

################## figure 2, scores over time ##################
a = df[df.condition != "HEK293T"]
fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.1), layout="constrained", sharex=True)
for ax, col, title in zip(
    axes.flat,
    ["contrast", "psnr", "ssim", "pcc", "spcc", "dice"],
    [
        "H2B contrast (P99 − median)",
        "PSNR (dB)",
        "SSIM",
        "PCC",
        "Spectral PCC",
        "Nuclear Dice",
    ],
):
    for key, c in zip(names[:2], colors):
        part = a[a.condition == key]
        for f, field in part.groupby("fov"):
            ax.plot(field.hours, field[col], color=c, alpha=0.26, lw=0.85)
        means = part.groupby("hours")[col].mean()
        ax.plot(means.index, means, "o-", color=c, label=key, ms=4)
    ax.set_title(title, loc="left")
    ax.set_xticks(sorted(a.hours.unique()))
    ax.grid(axis="y", alpha=0.2)
axes[0, 0].legend(frameon=False, fontsize=8)
fig.supxlabel(
    "Hours after treatment  /  thin lines show individual fields", fontsize=10
)
save(fig, "02_time")

################## figure 3, A549 versus HEK293T ##################
shift = pd.read_table("results/embedding_shift.tsv").query(
    "time==0 and condition!='ZIKV'"
)
fig, axes = plt.subplots(2, 4, figsize=(9.3, 5.1), layout="constrained")
for ax, col, title in zip(
    axes.flat,
    ["psnr", "ssim", "nrmse", "pcc", "spcc", "dice", "iou", "virtual_cosine_distance"],
    [
        "PSNR (dB)",
        "SSIM",
        "NRMSE",
        "PCC",
        "Spectral PCC",
        "Nuclear Dice",
        "Nuclear IoU",
        "Embedding distance",
    ],
):
    for j, key in enumerate(["Mock", "HEK293T"]):
        y = shift[shift.condition == key][col]
        ax.scatter(j + np.linspace(-0.08, 0.08, len(y)), y, c=colors[j * 2], s=23)
        ax.hlines(y.mean(), j - 0.23, j + 0.23, colors=colors[j * 2], lw=2)
    ax.set(xticks=[0, 1], xticklabels=["A549", "HEK293T"], xlim=(-0.5, 1.5))
    ax.set_title(title, loc="left")
    ax.grid(axis="y", alpha=0.2)
fig.supxlabel(
    "First frame  /  A549 Mock (3 fields) and HEK293T (2 fields)  /  bars show means",
    fontsize=10,
)
save(fig, "03_shift")

################## figure 4, scores versus AUROC ##################
series = pd.read_table("results/time_utility.tsv")
corr = (
    pd.read_table("results/associations.tsv")
    .query("endpoint=='virtual'")
    .set_index("metric")
)
fig, axes = plt.subplots(1, 3, figsize=(8.6, 3), layout="constrained", sharey=True)
for ax, col, title in zip(
    axes, ["psnr", "pcc", "spcc"], ["PSNR (dB)", "PCC", "Spectral PCC"]
):
    for r, c in zip(series.itertuples(), colors):
        ax.scatter(getattr(r, col), r.virtual, color=c, s=42, label=f"{r.hours:g} h")
    ax.set_xlabel(title)
    ax.set_title(f"Spearman ρ = {corr.loc[col, 'rho']:.2f}")
    ax.grid(alpha=0.25)
    ax.margins(0.2)
    ax.ticklabel_format(useOffset=False)
axes[0].set_ylabel("Virtual stain  /  held-out AUROC")
axes[-1].legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
save(fig, "04_utility")

################## figure 5, the two splits ##################
audit = pd.read_table("results/leakage.tsv")
fig, ax = plt.subplots(figsize=(7.1, 3.4), layout="constrained")
y = np.arange(4)[::-1]
ax.axvline(0.5, color="#8294a2", ls="--", lw=1)
ax.errorbar(
    audit.strict,
    y,
    xerr=[audit.strict - audit.low, audit.high - audit.strict],
    fmt="o",
    capsize=3,
    label="Field-disjoint  /  95% CI",
    color=colors[0],
)
ax.scatter(
    audit.random, y + 0.18, marker="D", label="Cell-random", color=colors[1], s=32
)
ax.set(
    yticks=y + 0.09,
    yticklabels=[
        "Phase statistics",
        "Phase · DynaCLR",
        "Real · DynaCLR",
        "Virtual · DynaCLR",
    ],
    xlim=(-0.02, 1.02),
    ylim=(-0.45, 3.6),
    xlabel="AUROC  /  ZIKV versus Mock  ·  3 fields from one well per condition",
)
ax.legend(ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01))
save(fig, "05_leakage")
