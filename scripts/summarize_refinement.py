#!/usr/bin/env python
# check the sensitivity tables
# usage: python scripts/summarize_refinement.py
import json
import platform
import time
from pathlib import Path
import numpy as np
import pandas as pd
from audit import KEYS, holm
from weights import digest, CACHE

dst = Path("results/refinement")


def read(name, n):
    table = pd.read_table(dst / (name + ".tsv"))
    if len(table) != n or table.duplicated().any():
        raise ValueError(name)
    return table


def main():
    # split tables
    m = read("matchings", 24)
    summary = read("fold_summary", 4).set_index("modality").loc[KEYS]
    exact = read("same_model_exact", 20)
    assert exact.observed.sum() == 1 and exact.positive_fields.nunique() == 20
    for k in KEYS:
        a = m[m.modality == k]
        assert len(a) == a.pairs.nunique() == 6
        np.testing.assert_allclose(a.within.mean(), exact.loc[exact.observed, k].item())
        np.testing.assert_allclose(a.within.mean(), summary.loc[k, "same_model_auc"])
        np.testing.assert_allclose(
            summary.loc[k, "exact_p"], (exact[k] >= a.within.mean() - 1e-12).mean()
        )
    np.testing.assert_allclose(holm(summary.exact_p), summary.holm)
    # patch tables
    c = read("correspondence", 26)
    fields = read("correspondence_fields", 8)
    assert fields.pairs.sum() == c.pairs.sum()
    assert c.advantage.isna().equals(c.n.eq(1))
    assert c.disjoint_advantage.isna().equals(c.pairs.eq(c.overlap_pairs))
    panel = read("panel", 10)
    assert np.isfinite(panel.select_dtypes("number")).all().all()
    df = read("replay", 26).merge(
        c, on=["condition", "fov", "sample", "time"], validate="1:1"
    )
    assert len(df) == 26
    np.testing.assert_allclose(df.dice, df["dice_1.5"])
    np.testing.assert_allclose(df.source_psnr, -20 * np.log10(df.source_nrmse))
    names = [
        "psnr",
        "source_psnr",
        "ssim",
        "source_ssim",
        "nrmse",
        "source_nrmse",
        "measured_fraction",
        "virtual_fraction",
        "dice_0.75",
        "dice_1.5",
        "dice_3.0",
        "phase_input_rms",
    ]
    assert np.isfinite(df[names]).all().all()
    table = df.groupby(["condition", "time"])[names].mean()
    table.to_csv(dst / "calibration_by_time.tsv", sep="\t")
    print(table.round(4).to_string())
    for key, part in fields.groupby(fields.condition == "HEK293T"):
        print("HEK" if key else "A549", part.mean(numeric_only=True).to_dict())
    # all 108 field resamples
    from itertools import product

    a = df[(df.condition == "Mock") & (df.time == 0)]
    b = df[df.condition == "HEK293T"]
    assert len(a) == 3 and len(b) == 2
    ix = np.array(list(product(range(3), repeat=3)))
    iy = np.array(list(product(range(2), repeat=2)))
    rows = []
    for k in ["psnr", "ssim", "nrmse", "dice_0.75", "dice_1.5", "dice_3.0"]:
        for mode in (
            ["primary", "source", "change"] if not k.startswith("dice") else ["primary"]
        ):

            def values(frame):
                if mode == "primary":
                    return frame[k].to_numpy()
                source = frame["source_" + k].to_numpy()
                return source if mode == "source" else source - frame[k].to_numpy()

            x, y = values(a), values(b)
            draws = y[iy].mean(1)[:, None] - x[ix].mean(1)
            assert draws.size == 108
            lo, hi = np.percentile(draws, [2.5, 97.5])
            rows.append(
                dict(
                    metric=k,
                    mode=mode,
                    Mock=x.mean(),
                    HEK=y.mean(),
                    difference=y.mean() - x.mean(),
                    low=lo,
                    high=hi,
                )
            )
    pd.DataFrame(rows).to_csv(dst / "calibration_contrasts.tsv", sep="\t", index=False)
    primary = pd.read_table("results/volumes.tsv")
    ids = primary["sample"]
    # checksum of every file
    files = [
        Path("data/subset.tsv"),
        Path("data/manifest.tsv"),
        Path("environment.yml"),
        Path("run_all.sh"),
    ]
    files.extend(sorted(Path("results").glob("*.tsv")))
    files.extend(sorted(Path("scripts").glob("*.py")))
    files.extend(sorted(Path("tests").glob("*.py")))
    files.extend(sorted(Path("figures").glob("*.*")))
    files.extend(sorted(dst.glob("*.tsv")))
    files.extend(
        CACHE / (s + suffix)
        for s in ids
        for suffix in (".npz", ".npy", "_features.npz")
    )
    from weights import ROOT

    hashes = {p.resolve().relative_to(ROOT).as_posix(): digest(p) for p in files}
    Path("logs/refinement_hashes.json").write_text(
        json.dumps(
            dict(
                python=platform.python_version(),
                created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                sha256=hashes,
            ),
            indent=2,
        )
    )
    print("all sensitivity tables are fine, saved", len(hashes), "checksums")


if __name__ == "__main__":
    main()
