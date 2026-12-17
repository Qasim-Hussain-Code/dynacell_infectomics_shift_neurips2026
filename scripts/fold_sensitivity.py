#!/usr/bin/env python
# try every balanced split
# usage: python scripts/fold_sensitivity.py
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd
from audit import KEYS, fold_score, holm, load_features, pair_matrix, predict


def all_matchings(x, y, g):
    # three fields per condition
    positive = np.unique(g[y == 1])
    negative = np.unique(g[y == 0])
    if (
        len(positive) != 3
        or len(negative) != 3
        or np.intersect1d(positive, negative).size
    ):
        raise ValueError("need three fields in each condition")
    # score all nine pairs
    pairs = {}
    for p in positive:
        for n in negative:
            test = np.flatnonzero((g == p) | (g == n))
            train = np.flatnonzero((g != p) & (g != n))
            s = fold_score(x, y, train, test)
            pairs[p, n] = (test, s)
    # combine into six splits
    rows = []
    for controls in permutations(negative):
        scores = np.full(len(y), np.nan)
        within = []
        for p, n in zip(positive, controls):
            test, values = pairs[p, n]
            scores[test] = values
            within.append(pair_matrix(y[test], g[test], values).item())
        if not np.isfinite(scores).all():
            raise ValueError("some patches were left without a score")
        rows.append(
            dict(
                pairs="|".join(f"{p}/{n}" for p, n in zip(positive, controls)),
                pooled=pair_matrix(y, g, scores).mean(),
                within=np.mean(within),
            )
        )
    return pd.DataFrame(rows)


def main():
    dst = Path("results/refinement")
    dst.mkdir(exist_ok=True)
    cells = pd.read_table("results/oof.tsv")
    x = load_features(cells)
    g = cells.fov.to_numpy()
    y = (cells.condition == "ZIKV").to_numpy(int)
    matches = []
    exact = []
    # all 20 label assignments
    for assignment in combinations(np.unique(g), 3):
        labels = np.isin(g, assignment).astype(int)
        actual = np.array_equal(labels, y)
        record = dict(positive_fields=",".join(assignment), observed=actual)
        for key in KEYS:
            block = all_matchings(x[key], labels, g)
            record[key] = block.within.mean()
            if actual:
                np.testing.assert_allclose(predict(x[key], y, g), cells[key], atol=1e-9)
                if not np.isclose(
                    block.pooled, pair_matrix(y, g, cells[key].to_numpy()).mean()
                ).any():
                    raise ValueError("the split from step 05 is not among the six")
                matches.append(block.assign(modality=key))
        exact.append(record)
    table = pd.DataFrame(exact)
    raw = pd.concat(matches, ignore_index=True)
    summary = (
        raw.groupby("modality", sort=False)
        .agg(
            pooled_min=("pooled", "min"),
            pooled_mean=("pooled", "mean"),
            pooled_max=("pooled", "max"),
            same_model_auc=("within", "mean"),
        )
        .reset_index()
    )
    summary["exact_p"] = [
        np.mean(table[k] >= table.loc[table.observed, k].item() - 1e-12)
        for k in summary.modality
    ]
    summary["holm"] = holm(summary.exact_p)
    for name, frame in [
        ("matchings", raw),
        ("same_model_exact", table),
        ("fold_summary", summary),
    ]:
        frame.to_csv(dst / (name + ".tsv"), sep="\t", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
