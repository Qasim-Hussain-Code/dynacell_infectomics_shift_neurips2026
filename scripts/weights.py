#!/usr/bin/env python
# download the model checkpoints
# usage: python scripts/weights.py
import time
from hashlib import sha256
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
# smoke predictions stay separate
DERIVED = Path.cwd() / "derived" if Path.cwd() == ROOT / "logs/smoke" else CACHE
REV = "204e2425a127be4be34c7003dc01d16ae9d7fe24"
HF = f"https://huggingface.co/biohub/DynaCell/resolve/{REV}/"
MODELS = {
    "h2b": (
        "vscyto3d_h2b.ckpt",
        386094120,
        "4f04d7cdd63a9cdacd2c7f1c654b6688d5e7e1d438e5a1b4fc680a5022ccc506",
    ),
    "embed": (
        "dynacell_embed/epoch=105-step=84800.ckpt",
        113806627,
        "9a89d38eae8aedd741520b20b786248b6040e245e51688ea7cd36eee4a2f53cd",
    ),
}


# sha256 of a file
def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(key):
    name, size, checksum = MODELS[key]
    path = CACHE / Path(name).name
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists() and digest(path) == checksum:
        return path
    part = path.with_suffix(".part")
    for attempt in range(3):
        try:
            with requests.get(HF + name, stream=True, timeout=(20, 90)) as r:
                r.raise_for_status()
                with part.open("wb") as stream:
                    for chunk in r.iter_content(1048576):
                        stream.write(chunk)
                        if stream.tell() > size:
                            raise ValueError("the model file is larger than it should be")
            if part.stat().st_size != size or digest(part) != checksum:
                raise ValueError(f"the checksum does not match for {name}, please try again")
            part.replace(path)
            return path
        except requests.RequestException:
            if attempt == 2:
                raise
            # wait and retry
            time.sleep(3)


if __name__ == "__main__":
    for key in MODELS:
        print(fetch(key), flush=True)
