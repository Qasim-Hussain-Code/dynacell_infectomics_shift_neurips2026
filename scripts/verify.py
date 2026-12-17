#!/usr/bin/env python
# check the finished run
# usage: python scripts/verify.py
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
from scipy.fft import rfftn, irfftn

from archives import SOURCES
from audit import KEYS, folds, holm, load_features, predict
from subset import design
from weights import CACHE, MODELS, digest


# correlation at every shift
def valid_ncc(image, template):
    def window_sum(x):
        for axis, width in enumerate(template.shape):
            x = np.moveaxis(x, axis, 0)
            sums = np.cumulative_sum(x, axis=0, include_initial=True)
            x = np.moveaxis(sums[width:] - sums[:-width], 0, axis)
        return x

    a = image - image.mean()
    b = template - template.mean()
    region = tuple(slice(0, n - m + 1) for n, m in zip(a.shape, b.shape))
    cross = irfftn(rfftn(a) * rfftn(b, s=a.shape).conj(), s=a.shape)[region]
    var = window_sum(a * a) - window_sum(a) ** 2 / b.size
    return cross / np.sqrt(var * (b * b).sum())


def registration(sample):
    # halve the xy resolution
    def reduce_xy(volume):
        return volume.astype(float).reshape(15, 192, 2, 192, 2).mean((2, 4))

    with np.load(CACHE / (sample + ".npz")) as tile:
        real = reduce_xy(tile["real"])
    pred = reduce_xy(np.load(CACHE / (sample + ".npy")))
    # find the best shift
    scores = valid_ncc(real, pred[3:-3, 8:-8, 8:-8])
    dz, dy, dx = np.array(np.unravel_index(scores.argmax(), scores.shape)) - [3, 8, 8]
    return dict(
        sample=sample,
        ncc_zero=scores[3, 8, 8],
        ncc_peak=scores.max(),
        dz=dz,
        dy=2 * dy,
        dx=2 * dx,
        limit=abs(dz) == 3 or max(abs(dy), abs(dx)) == 8,
    )


def read(name):
    table = pd.read_table("results/" + name + ".tsv")
    assert len(table) and not table.duplicated().any(), name
    assert not table.drop(columns=["hours"], errors="ignore").isna().any().any(), name
    assert not np.isinf(table.select_dtypes("number")).any().any(), name
    return table


# tiles, models and manifest
def check_inputs():
    subset = pd.read_table("data/subset.tsv")
    manifest = pd.read_table("data/manifest.tsv")
    assert list(
        subset[["condition", "group", "time", "sample"]].itertuples(
            index=False, name=None
        )
    ) == list(design(False))
    assert subset.source.nunique() == 8 and subset.crop_sha256.nunique() == 26
    assert manifest.sha256.str.fullmatch("[0-9a-f]{64}").all()
    for member, size, checksum in MODELS.values():
        path = CACHE / Path(member).name
        assert path.stat().st_size == size and digest(path) == checksum
        assert manifest.loc[manifest.member == member, "sha256"].tolist() == [checksum]
    for row in subset.itertuples():
        path = CACHE / (row.sample + ".npz")
        assert digest(path) == row.crop_sha256
        records = json.loads(path.with_suffix(".json").read_text())["records"]
        part = manifest[manifest["sample"] == row.sample]
        assert set(records) == set(part.member)
        for r in part.itertuples():
            assert (r.url, r.source_bytes, r.etag) == SOURCES[row.condition]
            assert r.group == row.group and 0 <= r.offset < r.source_bytes
            assert list(records[r.member]) == [r.offset, r.bytes, r.sha256]
        with np.load(path) as tile:
            for img in [tile["phase"], tile["real"], np.load(path.with_suffix(".npy"))]:
                assert img.shape == (15, 384, 384) and img.dtype == np.float32
                assert np.isfinite(img).all() and img.std() > 0
    return subset


# image scores and contrasts
def check_scores(subset):
    v = read("volumes")
    qc = read("qc")
    shift = read("embedding_shift")
    for table in (qc, shift, v):
        assert sorted(table["sample"]) == sorted(subset["sample"])
    pd.testing.assert_frame_equal(v, shift[v.columns])
    np.testing.assert_allclose(v.iou, v.dice / (2 - v.dice))
    np.testing.assert_allclose(v.psnr, -20 * np.log10(v.nrmse))
    assert v[["pcc", "spcc", "ssim"]].abs().le(1).all().all()
    assert ((v.dice >= 0) & (v.dice <= 1)).all()
    for col in ("time", "fov"):
        key = ["condition", col]
        expected = v.groupby(key).mean(numeric_only=True)
        pd.testing.assert_frame_equal(read("by_" + col).set_index(key), expected)
    comparisons = read("contrasts")
    assert len(comparisons) == 52
    for r in comparisons.itertuples():
        group = (
            shift[shift.condition == r.contrast]
            if r.contrast != "A549"
            else shift[shift.condition != "HEK293T"]
        )
        domain = r.contrast == "HEK293T"
        ref = shift[shift.condition == "Mock"] if domain else group
        x = ref.loc[ref.time == 0, r.metric].mean()
        y = group.loc[group.time == (0 if domain else 9), r.metric].mean()
        np.testing.assert_allclose(
            [x, y, y - x], [r.reference, r.comparison, r.change], atol=1e-8
        )
        assert r.low <= r.change <= r.high
    return v


def independent_auc(df, key):
    # every field weighs equally
    return roc_auc_score(
        df.condition == "ZIKV",
        df[key],
        sample_weight=1 / df.groupby("fov").fov.transform("size"),
    )


# AUROC, intervals and p-values
def check_audit(v):
    cells = read("cells")
    assert set(cells["sample"]) == set(v["sample"])
    scored = read("oof")
    pd.testing.assert_frame_equal(
        scored[cells.columns],
        cells[cells.condition != "HEK293T"].reset_index(drop=True),
    )
    g = scored.fov.to_numpy()
    y = (scored.condition == "ZIKV").to_numpy(int)
    for train, test in folds(g, y):
        assert not set(g[train]) & set(g[test])
    leakage = read("leakage").set_index("modality")
    exact = read("exact")
    perm = pd.read_table("results/permutations.tsv")
    assert len(exact) == 20 and len(perm) == 1000
    draws = np.random.default_rng(2026).integers(20, size=1000)
    np.testing.assert_allclose(exact[KEYS].to_numpy()[draws], perm)
    np.testing.assert_array_equal(np.bincount(draws), exact.draws)
    series = read("time_utility").set_index("time")
    assert len(series) == 4
    pos, neg = (sorted(set(g[y == k])) for k in (1, 0))
    rng = np.random.default_rng(2026)

    # bootstrap a second way
    def counts(ids):
        draws = rng.integers(len(ids), size=(5000, len(ids)))
        return np.eye(len(ids))[draws].mean(1)

    weights = counts(pos)[:, :, None] * counts(neg)[:, None, :]

    def samples(key):
        matrix = np.array(
            [
                [independent_auc(scored[scored.fov.isin([p, n])], key) for n in neg]
                for p in pos
            ]
        )
        return (weights * matrix).sum((1, 2))

    base = samples("classical")
    for key in KEYS:
        r = leakage.loc[key]
        auc = independent_auc(scored, key)
        dist = samples(key)
        for estimates, bounds in [
            (dist, [r.low, r.high]),
            (dist - base, [r.delta_low, r.delta_high]),
            (samples(key + "_random") - dist, [r.gap_low, r.gap_high]),
        ]:
            np.testing.assert_allclose(
                np.percentile(estimates, [2.5, 97.5]), bounds, atol=1e-12
            )
        np.testing.assert_allclose(
            [
                auc,
                independent_auc(scored, key + "_random"),
                auc - leakage.loc["classical", "strict"],
            ],
            [r.strict, r.random, r.delta],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            [
                (1 + (perm[key] >= auc - 1e-12).sum()) / 1001,
                (exact[key] >= auc - 1e-12).mean(),
            ],
            [r.p, r.exact_p],
        )
        for t, part in scored.groupby("time"):
            np.testing.assert_allclose(independent_auc(part, key), series.loc[t, key])
    np.testing.assert_allclose(holm(leakage.p), leakage.holm)
    np.testing.assert_allclose(holm(leakage.exact_p), leakage.exact_holm)
    # patches inside the image
    mask = ~scored.reflected.to_numpy()
    subset = scored.loc[mask, ["fov", "condition", "sample", "time"]].copy()
    x = load_features(scored)
    if set(subset.fov) != set(g):
        raise ValueError("a field has no patch that lies fully inside the image")
    rows = []
    for key in KEYS:
        subset[key] = predict(x[key][mask], y[mask], g[mask])
        rows.append(
            dict(
                modality=key,
                n_patches=len(subset),
                n_fovs=subset.fov.nunique(),
                n_tiles=subset["sample"].nunique(),
                strict=independent_auc(subset, key),
            )
        )
    pd.DataFrame(rows).to_csv("results/unpadded.tsv", sep="\t", index=False)
    for r in read("associations").itertuples():
        np.testing.assert_allclose(
            series[r.metric].rank().corr(series[r.endpoint].rank()), r.rho, atol=1e-12
        )


# logs and figures
def check_outputs():
    history = pd.read_table("logs/runtime.tsv")
    disk_history = pd.read_table("logs/disk_usage.tsv")
    pd.testing.assert_frame_equal(
        history[["mode", "step"]], disk_history[["mode", "step"]]
    )
    # last full run only
    end = history.index[history["mode"] == "full"][-1] + 1
    runtime = history.iloc[end - 12 : end]
    disk = disk_history.iloc[end - 12 : end]
    summary = json.loads(Path("logs/full_run.json").read_text())
    assert list(runtime.step) == list(disk.step) and (runtime.exit_code == 0).all()
    assert list(runtime["mode"]) == ["smoke"] * 4 + ["gate"] + ["full"] * 7
    assert runtime.peak_rss_bytes.max() == summary["peak_step_rss_bytes"] < 12e9
    assert runtime.seconds.sum() <= summary["elapsed_seconds"] + 0.01 < 7200
    assert disk.after_bytes.max() < 6e9
    assert (
        json.loads(Path("logs/versions.json").read_text())["pytorch-metric-learning"]
        == "2.9.0"
    )
    figures = sorted(Path("figures").glob("*.png"))
    assert len(figures) == 5
    for path in figures:
        with Image.open(path) as img:
            assert abs(img.info["dpi"][0] - 300) < 0.1
            img.load()
        pdf = path.with_suffix(".pdf").read_bytes()
        assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")


if __name__ == "__main__":
    subset = check_inputs()
    v = check_scores(subset)
    check_audit(v)
    check_outputs()
    checks = pd.DataFrame([registration(s) for s in v["sample"]])
    assert checks.ncc_zero.le(checks.ncc_peak).all() and checks.ncc_peak.le(1).all()
    checks.to_csv("results/registration.tsv", sep="\t", index=False)
    print(
        "all checks passed: 26 tiles and predictions, the tables, the logs and the five figures"
    )
