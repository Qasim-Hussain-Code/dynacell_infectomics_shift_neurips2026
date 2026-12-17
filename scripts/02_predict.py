#!/usr/bin/env python
# step 02: virtual staining
# usage: python scripts/02_predict.py
import numpy as np
import pandas as pd
from models import infer, load
from weights import CACHE, DERIVED

model = load("h2b")
for sample in pd.read_table("data/subset.tsv")["sample"]:
    with np.load(CACHE / (sample + ".npz")) as tile:
        prediction = infer(model, tile)
    np.save(DERIVED / (sample + ".npy"), prediction)
    print(sample, float(prediction.mean()), float(prediction.std()), flush=True)
