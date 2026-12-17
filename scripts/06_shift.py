#!/usr/bin/env python
# step 06: domain shift
# usage: python scripts/06_shift.py
import numpy as np
import pandas as pd
from audit import KEYS, interval, load_features, pair_matrix
from scipy.stats import spearmanr

metrics = [
    "psnr",
    "ssim",
    "nrmse",
    "pcc",
    "spcc",
    "dice",
    "iou",
    "raw_mean",
    "contrast",
    "pred_contrast",
]
df = pd.read_table("results/volumes.tsv")
cells = pd.read_table("results/cells.tsv")
features = load_features(cells)
scores = pd.read_table("results/oof.tsv")
a = df.query("condition!='HEK293T'")

################## AUROC at each time ##################
rows = []
for t, part in scores.groupby("time"):
    auc = {
        k: pair_matrix(
            (part.condition == "ZIKV").to_numpy(int),
            part.fov.to_numpy(),
            part[k].to_numpy(),
        ).mean()
        for k in KEYS
    }
    row = a[a.time == t][metrics].mean().to_dict()
    rows.append(dict(time=t, hours=a[a.time == t].hours.mean(), **row, **auc))
series = pd.DataFrame(rows)
series.to_csv("results/time_utility.tsv", sep="\t", index=False)

# rank correlations over time
corr = []
for metric in ["psnr", "ssim", "nrmse", "pcc", "spcc"]:
    for endpoint in ["virtual", "dice"]:
        corr.append(
            dict(
                metric=metric,
                endpoint=endpoint,
                n_times=len(series),
                rho=spearmanr(series[metric], series[endpoint]).statistic,
            )
        )
pd.DataFrame(corr).to_csv("results/associations.tsv", sep="\t", index=False)

################## embedding distance ##################
for k in ["virtual", "real", "phase"]:
    x = features[k]
    unit = x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-10)
    groups = cells.groupby("sample").indices
    means = {s: unit[idx].mean(0) for s, idx in groups.items()}
    # first frame Mock average
    ref = np.mean(
        [means[s] for s in a.query("condition=='Mock' and time==0")["sample"]], axis=0
    )
    name = k + "_cosine_distance"
    df[name] = [
        1 - np.dot(means[s], ref) / (np.linalg.norm(means[s]) * np.linalg.norm(ref))
        for s in df["sample"]
    ]
    metrics.append(name)
df.to_csv("results/embedding_shift.tsv", sep="\t", index=False)

################## time and cell line changes ##################
rows = []
for key in ["Mock", "ZIKV", "A549", "HEK293T"]:
    domain = key == "HEK293T"
    cur = df if key == "A549" else df[df.condition == key]
    if key == "A549":
        cur = cur[cur.condition != "HEK293T"]
    left = (
        (df[df.condition == "Mock"] if domain else cur)
        .query("time==0")
        .sort_values("fov")
    )
    right = cur[cur.time == (0 if domain else 9)].sort_values("fov")
    if not domain:
        assert list(left.fov) == list(right.fov)
    # bootstrap over whole fields
    rng = np.random.default_rng(2026)
    ix = rng.integers(len(left), size=(5000, len(left)))
    iy = rng.integers(len(right), size=(5000, len(right))) if domain else ix
    for m in metrics:
        x, y = left[m].to_numpy(), right[m].to_numpy()
        lo, hi = interval(y[iy].mean(1) - x[ix].mean(1))
        rows.append(
            dict(
                contrast=key,
                metric=m,
                reference=x.mean(),
                comparison=y.mean(),
                change=y.mean() - x.mean(),
                low=lo,
                high=hi,
            )
        )
pd.DataFrame(rows).to_csv("results/contrasts.tsv", sep="\t", index=False)
