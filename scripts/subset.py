# pick and cut tiles
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

from archives import Remote
from weights import CACHE

# frames every 6 h
TIMES = (0, 3, 6, 9)
SIDE = 384
# voxel size, micrometres
SPACING = {True: [0.205, 0.116, 0.116], False: [0.174, 0.1494, 0.1494]}


def design(smoke):
    for key in ("Mock", "ZIKV", "HEK293T"):
        for i in range(2 if key == "HEK293T" else 3):
            group = (
                f"figure_4.zarr/0/HIST2H2BE/{i:03d}001"
                if key == "HEK293T"
                else f"0/0/fov{i:04d}"
            )
            for t in (0,) if key == "HEK293T" else TIMES:
                yield key, group, t, f"{key}_{i}_t{t}"
                if smoke:
                    return


# shape, channels, voxel size
def checked_metadata(meta, attrs, hek):
    expected = [32, 8, 100, 1569, 1304] if hek else [10, 3, 48, 640, 960]
    if meta["shape"] != expected or meta.get("data_type", meta.get("dtype")) != (
        "<f4" if hek else "float32"
    ):
        raise ValueError("the image has a different shape or data type than expected")
    ome = attrs if hek else attrs["ome"]
    if "".join(a["name"] for a in ome["multiscales"][0]["axes"]).upper() != "TCZYX":
        raise ValueError("the image axes are not in TCZYX order")
    labels = [c["label"] for c in ome["omero"]["channels"]]
    grid = ome["multiscales"][0]
    dataset = grid["datasets"][0]
    if (
        dataset["path"] != "0"
        or any(a["unit"] != "micrometer" for a in grid["axes"][2:])
        or dataset["coordinateTransformations"]
        != [{"type": "scale", "scale": [1, 1, *SPACING[hek]]}]
    ):
        raise ValueError("the image grid or voxel spacing is not the expected one")
    channels = (
        [
            "Phase",
            "Organelle",
            "Membrane",
            "Nuclei-prediction",
            "Membrane-prediction",
            "Nuclei-segmentation",
            "Membrane-segmentation",
            "Brightfield",
        ]
        if hek
        else ["Phase3D", "Brightfield", "Nuclei"]
    )
    if labels != channels:
        raise ValueError(f"the image has other channel names than expected: {labels}")
    if not hek and (
        meta["dimension_names"] != list("TCZYX")
        or meta["codecs"][0]["configuration"]["chunk_shape"] != [1, 1, 16, 640, 960]
    ):
        raise ValueError("the image is stored in other chunks than expected")
    return labels


def payload(r, name):
    info = r.z.getinfo(name)
    if info.compress_type != 0:
        raise ValueError("this part of the zip is compressed and cannot be read in pieces")
    offset = info.header_offset
    head = r.get(offset, 30)
    if head[:4] != b"PK\x03\x04":
        raise ValueError(name)
    return offset + 30 + sum(struct.unpack_from("<HH", head, 26)), info.file_size


# two chunks per tile
def a549(r, group, t, labels):
    import google_crc32c
    import numpy as np
    from numcodecs import Blosc

    name = f"{group}/0/c/{t}/0/0/0/0"
    start, n = payload(r, name)

    def part(offset, length, tag):
        data = r.get(start + offset, length)
        r.records[name + "#" + tag] = (start + offset, length, sha256(data).hexdigest())
        return data

    index = part(n - 148, 148, "index")
    if struct.pack("<I", google_crc32c.value(index[:-4])) != index[-4:]:
        raise ValueError("the chunk index does not match its checksum")

    def channel(label):
        c = labels.index(label)
        off, size = struct.unpack_from("<QQ", index, (3 * c + 1) * 16)
        if off + size > n - 148:
            raise ValueError("the chunk index points outside the file")
        data = part(off, size, f"c{c}-z1")
        block = np.frombuffer(Blosc().decode(data), dtype="<f4").reshape(16, 640, 960)
        return block[:15, 128:512, 288:672].copy()

    return [channel(c) for c in ["Phase3D", "Nuclei"]]


# 13 planes, then resample
def hek_tile(r, group, t, labels, meta):
    import numpy as np
    import zarr
    from scipy.ndimage import zoom

    if meta["chunks"] != [1, 8, 1, 1569, 1304] or "HIST2H2BE" not in group:
        raise ValueError(group)

    def plane(z):
        from zarr.core.buffer import default_buffer_prototype

        buffer = default_buffer_prototype().buffer.from_bytes
        chunk = f"{t}/0/{z}/0/0"
        store = zarr.storage.MemoryStore(
            {
                ".zarray": buffer(json.dumps(meta).encode()),
                chunk: buffer(r.member(group + "/0/" + chunk)),
            }
        )
        a = zarr.open_array(store, mode="r", zarr_format=2)
        return a[t, :, z, 537:1031, 405:899][
            [labels.index("Phase"), labels.index("Organelle")]
        ]

    with ThreadPoolExecutor(3) as pool:
        raw = np.stack(list(pool.map(plane, range(44, 57))), axis=1)
    return [
        zoom(
            vol,
            (15 / 13, SIDE / 494, SIDE / 494),
            order=1,
            grid_mode=True,
            mode="nearest",
        )
        for vol in raw
    ]


def download(key, group, t, sample):
    import numpy as np
    from weights import digest

    path = CACHE / (sample + ".npz")
    sidecar = path.with_suffix(".json")
    # skip finished tiles
    if path.exists() and sidecar.exists():
        row = json.loads(sidecar.read_text())
        if (
            digest(path) == row["crop_sha256"]
            and row["group"] == group
            and row["sample"] == sample
            and row["time"] == t
            and row["condition"] == key
            and row["fov"] == sample.rsplit("_", 1)[0]
        ):
            return row
    print("downloading", sample, flush=True)
    r = Remote(key)
    hek = key == "HEK293T"
    meta = json.loads(r.member(group + "/0/" + (".zarray" if hek else "zarr.json")))
    attrs = json.loads(r.member(group + ("/.zattrs" if hek else "/zarr.json")))
    if not hek:
        attrs = attrs["attributes"]
        if (
            attrs["condition"].lower() != key.lower()
            or attrs["hpi_values"][t] != 5 + 2 * t
        ):
            raise ValueError("the condition or time in the file is not the one we asked for")
    labels = checked_metadata(meta, attrs, hek)
    # intensity statistics for scaling
    if hek:
        phase, real = hek_tile(r, group, t, labels, meta)
        mean, std = float(phase.mean()), float(phase.std())
        median = float(np.median(real))
        iqr = float(np.ptp(np.percentile(real, [25, 75])))
    else:
        phase, real = a549(r, group, t, labels)
        norm = attrs["normalization"]
        p, g = [norm[c]["fov_statistics"] for c in ("Phase3D", "Nuclei")]
        mean, std, median, iqr = p["mean"], p["std"], g["median"], g["iqr"]
    if (
        not np.isfinite([mean, std, median, iqr]).all()
        or min(std, iqr) <= 0
        or not all(
            x.shape == (15, SIDE, SIDE)
            and x.dtype == np.float32
            and np.isfinite(x).all()
            and np.ptp(x) > 0
            for x in (phase, real)
        )
    ):
        raise ValueError("empty or broken image tile " + sample)
    np.savez(path, phase=phase, real=real, mean=mean, std=std, median=median, iqr=iqr)
    row = dict(
        sample=sample,
        condition=key,
        group=group,
        time=t,
        fov=sample.rsplit("_", 1)[0],
        hours=None if hek else attrs["hpi_values"][t],
        source=group
        if hek
        else str(attrs["plate_id"]) + "/" + str(attrs["source_position"]),
        shape=str(meta["shape"]),
        dtype="float32",
        channels=str(labels),
        crop_sha256=digest(path),
        records=r.records,
    )
    sidecar.write_text(json.dumps(row, indent=2))
    return row
