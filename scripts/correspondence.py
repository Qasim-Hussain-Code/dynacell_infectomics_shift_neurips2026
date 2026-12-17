#!/usr/bin/env python
# matched versus mismatched patches
# usage: python scripts/correspondence.py
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from weights import CACHE


# same and different locations
def paired(real, virtual):
    if real.shape != virtual.shape or real.ndim != 2 or len(real) < 1:
        raise ValueError("the measured and virtual patches do not match")

    def unit(a):
        n = np.linalg.norm(a, axis=1, keepdims=True)
        if not np.all(np.isfinite(n) & (n > 0)):
            raise ValueError("empty or missing embeddings")
        return a / n

    scores = unit(real.astype(float)) @ unit(virtual.astype(float)).T
    same = np.diag(scores).mean()
    other = (
        scores[~np.eye(len(scores), dtype=bool)].mean() if len(scores) > 1 else np.nan
    )
    return same, other


def residual(x):
    # remove field, time means
    if x.shape != (6, 4) or not np.isfinite(x).all():
        raise ValueError("need six fields at four times")
    return x - x.mean(0) - x.mean(1, keepdims=True) + x.mean()


def main():
    dst = Path("results/refinement")
    dst.mkdir(exist_ok=True)
    volumes = pd.read_table("results/volumes.tsv")
    cells = pd.read_table("results/cells.tsv")
    rows = []
    for sample in volumes["sample"]:
        c = cells[cells["sample"] == sample]
        with np.load(CACHE / (sample + "_features.npz")) as f:
            if len(c) != len(f["real"]):
                raise ValueError(sample)
            same, other = paired(f["real"], f["virtual"])
        # nearby patches can overlap
        coords = c[["y", "x"]].to_numpy()
        overlap = np.all(np.abs(coords[:, None] - coords[None, :]) < 160, axis=-1)
        # patches without overlap
        with np.load(CACHE / (sample + "_features.npz")) as f:
            r, v = (f[k].astype(float) for k in ("real", "virtual"))
        sim = (r / np.linalg.norm(r, axis=1, keepdims=True)) @ (
            v / np.linalg.norm(v, axis=1, keepdims=True)
        ).T
        i, j = np.where(~overlap)
        disjoint = (sim[i, i] - sim[i, j]).mean() if len(i) else np.nan
        rows.append(
            dict(
                sample=sample,
                n=len(c),
                same=same,
                other=other,
                advantage=same - other,
                disjoint_advantage=disjoint,
                overlap_pairs=np.triu(overlap, 1).sum(),
                pairs=len(c) * (len(c) - 1) // 2,
            )
        )
    df = volumes.merge(pd.DataFrame(rows), on="sample", validate="1:1")
    df.to_csv(dst / "correspondence.tsv", sep="\t", index=False)
    # average within each field
    fields = df.groupby(["condition", "fov"]).agg(
        eligible=("advantage", "count"),
        same=("same", "mean"),
        advantage=("advantage", "mean"),
        disjoint=("disjoint_advantage", "mean"),
        disjoint_tiles=("disjoint_advantage", "count"),
        pairs=("pairs", "sum"),
        overlap=("overlap_pairs", "sum"),
    )
    fields.to_csv(dst / "correspondence_fields.tsv", sep="\t")
    print(fields)
    a = df[df.condition != "HEK293T"]
    rows = []

    def matrix(k):
        return a.pivot(index="fov", columns="time", values=k).to_numpy()

    for metric in ["psnr", "ssim", "nrmse", "pcc", "spcc"]:
        for endpoint in ["dice", "same"]:
            x, y = matrix(metric), matrix(endpoint)
            # four times per field
            rhos = [spearmanr(u, v).statistic for u, v in zip(x, y)]
            rows.append(
                dict(
                    metric=metric,
                    endpoint=endpoint,
                    time_mean_rho=spearmanr(x.mean(0), y.mean(0)).statistic,
                    within_field_median_rho=np.median(rhos),
                    within_min=min(rhos),
                    within_max=max(rhos),
                    residual_r=np.corrcoef(residual(x).ravel(), residual(y).ravel())[
                        0, 1
                    ],
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(dst / "panel.tsv", sep="\t", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
