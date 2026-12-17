#!/usr/bin/env python
# step 04: patch features
# usage: python scripts/04_features.py
import numpy as np
import pandas as pd
from models import embed, load
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from weights import CACHE, DERIVED


# nuclei from phase only
def centers(phase):
    smooth = ndi.gaussian_filter(phase.mean(0), sigma=10)
    return peak_local_max(
        smooth,
        min_distance=50,
        threshold_abs=threshold_otsu(smooth),
        exclude_border=36,
        num_peaks=20,
    )


# simple texture statistics
def stats(x):
    grad = np.hypot(*np.gradient(x))
    return [
        x.mean(),
        x.std(),
        *np.percentile(x, [10, 50, 90]),
        grad.mean(),
        grad.var(),
        ndi.laplace(x).var(),
        np.mean(abs(x - ndi.gaussian_filter(x, 3))),
    ]


def crops(image, points):
    pad = np.pad(image, 80, mode="reflect")
    return [pad[y : y + 160, x : x + 160] for y, x in points]


def main():
    encoder = load("embed")
    values = []
    for row in pd.read_table("data/subset.tsv").itertuples():
        with np.load(CACHE / (row.sample + ".npz")) as tile:
            phase = tile["phase"]
            real = tile["real"]
        virtual = np.load(DERIVED / (row.sample + ".npy"))
        # same points, every channel
        points = centers(phase)
        if (
            not np.isfinite([phase.std(), real.std(), virtual.std()]).all()
            or min(phase.std(), real.std(), virtual.std()) <= 0
        ):
            raise ValueError("flat or missing image values in " + row.sample)
        if len(points) == 0:
            raise ValueError("no nuclei found in the phase image of " + row.sample)
        features = {}
        for key, vol in [("real", real), ("virtual", virtual), ("phase", phase)]:
            norm = (vol - vol.mean()) / vol.std()
            mip = norm[7] if key == "phase" else norm.max(0)
            features[key] = embed(encoder, crops(mip, points))
        features["classical"] = np.array([stats(x) for x in crops(phase[7], points)])
        for i, (y, x) in enumerate(points):
            values.append(
                dict(
                    sample=row.sample,
                    fov=row.fov,
                    time=row.time,
                    condition=row.condition,
                    y=y,
                    x=x,
                    reflected=bool(min(y, x) < 80 or max(y, x) > 304),
                )
            )
        np.savez(DERIVED / (row.sample + "_features.npz"), **features)
        print(row.sample, len(points), flush=True)
    pd.DataFrame(values).to_csv("results/cells.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
