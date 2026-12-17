#!/usr/bin/env python
# step 01: download data
# usage: python scripts/01_fetch_dynacell_subset.py [--smoke]
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from archives import SOURCES
from subset import design, download
from weights import HF, MODELS, fetch


def main():
    # model checkpoints
    manifest = []
    for key, (name, size, checksum) in MODELS.items():
        fetch(key)
        manifest.append(
            dict(
                url=HF + name,
                source_bytes=size,
                member=name,
                bytes=size,
                sha256=checksum,
            )
        )
    # image tiles
    with ThreadPoolExecutor(3) as pool:
        rows = list(
            pool.map(lambda args: download(*args), design("--smoke" in sys.argv))
        )
    # list every downloaded part
    for row in rows:
        url, n, etag = SOURCES[row["condition"]]
        for name, (offset, length, checksum) in sorted(row.pop("records").items()):
            manifest.append(
                dict(
                    url=url,
                    source_bytes=n,
                    etag=etag,
                    group=row["group"],
                    sample=row["sample"],
                    member=name,
                    offset=str(offset),
                    bytes=length,
                    sha256=checksum,
                )
            )
    data = pd.DataFrame(rows)
    if data.groupby("source").fov.nunique().max() > 1:
        raise ValueError("two fields come from the same source position")
    data.to_csv("data/subset.tsv", sep="\t", index=False)
    pd.DataFrame(manifest).to_csv("data/manifest.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
