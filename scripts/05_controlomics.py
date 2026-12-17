#!/usr/bin/env python
# step 05: classify fields
# usage: python scripts/05_controlomics.py
import numpy as np
import pandas as pd
from audit import (
    KEYS,
    bootstrap,
    holm,
    interval,
    load_features,
    nulls,
    pair_matrix,
    predict,
)

cells = (
    pd.read_table("results/cells.tsv")
    .query("condition != 'HEK293T'")
    .reset_index(drop=True)
)
features = load_features(cells)
g = cells.fov.to_numpy()
y = (cells.condition == "ZIKV").to_numpy(dtype=int)

################## permutation null ##################
null, exact, assignments, draws = nulls(features, y, g)
distribution = pd.DataFrame(exact, columns=KEYS)
distribution["positive_fields"] = [",".join(a) for a in assignments]
distribution["draws"] = np.bincount(draws, minlength=len(assignments))
distribution.to_csv("results/exact.tsv", sep="\t", index_label="assignment")
np.savetxt(
    "results/permutations.tsv",
    null,
    delimiter="\t",
    header="\t".join(KEYS),
    comments="",
)

################## field and random splits ##################
report = []
for j, key in enumerate(KEYS):
    strict = predict(features[key], y, g)
    naive = predict(features[key], y, g, False)
    cells[key] = strict
    cells[key + "_random"] = naive
    # AUROC with bootstrap interval
    m = pair_matrix(y, g, strict)
    auc = m.mean()
    dist = bootstrap(m)
    if key == "classical":
        base, base_dist = auc, dist
    lo, hi = interval(dist)
    dl, dh = interval(dist - base_dist)
    # gain from random split
    leaky = pair_matrix(y, g, naive)
    ll, lh = interval(bootstrap(leaky) - dist)
    report.append(
        dict(
            modality=key,
            strict=auc,
            low=lo,
            high=hi,
            random=leaky.mean(),
            gap=leaky.mean() - auc,
            gap_low=ll,
            gap_high=lh,
            delta=auc - base,
            delta_low=dl,
            delta_high=dh,
            p=(1 + np.sum(null[:, j] >= auc - 1e-12)) / 1001,
            exact_p=np.mean(exact[:, j] >= auc - 1e-12),
        )
    )

# adjust and save
out = pd.DataFrame(report)
out["holm"] = holm(out.p)
out["exact_holm"] = holm(out.exact_p)
out.to_csv("results/leakage.tsv", sep="\t", index=False)
cells.to_csv("results/oof.tsv", sep="\t", index=False)
print(out.round(4).to_string(index=False))
