#!/usr/bin/env python
# rescale with A549 statistics
# usage: python scripts/replay.py
import numpy as np
import pandas as pd
from metrics import overlap, segment
from weights import CACHE, MODELS, digest
from pathlib import Path
from skimage.metrics import structural_similarity


def run():
    dst = Path("results/refinement")
    dst.mkdir(exist_ok=True)
    name, _, checksum = MODELS["h2b"]
    if digest(CACHE / name) != checksum:
        raise ValueError("the model file does not match its checksum")
    data = pd.read_table("data/subset.tsv").merge(
        pd.read_table("results/volumes.tsv")[["sample", "span", "dice", "pcc"]],
        on="sample",
        validate="1:1",
    )
    if len(data) != 26:
        raise ValueError("need all 26 tiles, please run the full pipeline first")
    # first frames, A549 only
    qc = pd.read_table("results/qc.tsv").merge(
        data[["sample", "fov", "time", "condition"]], on="sample"
    )
    ref = qc[(qc.time == 0) & (qc.condition != "HEK293T")]
    rows = []
    for r in data.itertuples():
        path = CACHE / (r.sample + ".npz")
        if digest(path) != r.crop_sha256:
            raise ValueError(r.sample)
        with np.load(path) as z:
            tile = dict(z)
        a = tile["real"]
        b = np.load(path.with_suffix(".npy"))
        x = tile["phase"]
        normalized = (x - tile["mean"]) / tile["std"]
        local = (x - x.mean()) / x.std()
        input_rms = np.sqrt(np.mean((normalized - local) ** 2))
        del normalized, local
        # leave this field out
        fields = ref[ref.fov != r.fov]
        # swap the output scale
        m, s = fields.target_median.median(), fields.target_iqr.median()
        fixed = ((b.astype(float) - tile["median"]) / tile["iqr"] * s + m).astype(
            "float32"
        )
        err = np.sqrt(np.mean((fixed - a) ** 2, dtype=float)) / r.span
        row = dict(
            sample=r.sample,
            condition=r.condition,
            fov=r.fov,
            time=r.time,
            phase_input_rms=input_rms,
            source_median=m,
            source_iqr=s,
            source_nrmse=err,
            source_psnr=-20 * np.log10(err),
            source_ssim=structural_similarity(a, fixed, data_range=r.span),
        )
        # three smoothing widths
        for sigma in [0.75, 1.5, 3.0]:
            u, v = segment(a, sigma), segment(b, sigma)
            dice, iou = overlap(u, v)
            row.update({f"dice_{sigma}": dice, f"iou_{sigma}": iou})
            if sigma == 1.5:
                np.testing.assert_allclose(dice, r.dice)
                row.update(measured_fraction=u.mean(), virtual_fraction=v.mean())
        if r.condition == "HEK293T":
            assert input_rms < 1e-5
        rows.append(row)
        print(r.sample, row["source_psnr"], flush=True)
    pd.DataFrame(rows).to_csv(dst / "replay.tsv", sep="\t", index=False)


if __name__ == "__main__":
    run()
