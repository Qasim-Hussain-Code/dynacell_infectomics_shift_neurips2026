#!/usr/bin/env python
# step 03: image scores
# usage: python scripts/03_score_volumes.py
import numpy as np
import pandas as pd
from metrics import alignment, compare
from subset import SPACING
from weights import CACHE, DERIVED

data = pd.read_table("data/subset.tsv")
out = []
qc = []
for field, part in data.groupby("fov"):
    for row in part.sort_values("time").itertuples():
        with np.load(CACHE / (row.sample + ".npz")) as tile:
            real = tile["real"]
            phase = tile["phase"]
            hek = row.condition == "HEK293T"
            # voxel size after resampling
            native = np.array(SPACING[hek])
            effective = native * (
                np.array([13 / 15, 494 / 384, 494 / 384]) if hek else 1
            )
            qc.append(
                dict(
                    sample=row.sample,
                    z_um=effective[0],
                    xy_um=effective[1],
                    phase_mean=float(tile["mean"]),
                    phase_sd=float(tile["std"]),
                    target_median=float(tile["median"]),
                    target_iqr=float(tile["iqr"]),
                    normalized_mean=(phase.mean() - float(tile["mean"]))
                    / float(tile["std"]),
                    normalized_sd=phase.std() / float(tile["std"]),
                    **alignment(phase, real),
                )
            )
        # range from first frame
        if row.time == 0:
            span = float(np.ptp(np.percentile(real, [0.1, 99.9])))
        virtual = np.load(DERIVED / (row.sample + ".npy"))
        out.append(
            dict(
                fov=field,
                condition=row.condition,
                time=row.time,
                hours=row.hours,
                sample=row.sample,
                span=span,
                **compare(real, virtual, span),
            )
        )

# save the tables
df = pd.DataFrame(out)
pd.DataFrame(qc).to_csv("results/qc.tsv", sep="\t", index=False)
df.to_csv("results/volumes.tsv", sep="\t", index=False)
for col in ["fov", "time"]:
    df.groupby(["condition", col]).mean(numeric_only=True).to_csv(
        f"results/by_{col}.tsv", sep="\t"
    )
print(df[["condition", "time", "pcc", "spcc", "dice"]].round(3))
