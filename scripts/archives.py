# read remote zip parts
import hashlib
import io
import threading
import time
import zipfile

import requests
from weights import CACHE

S3 = "https://dynacell.s3.us-west-2.amazonaws.com/v1/data/biohub-a549/test/H2B_"
SOURCES = {
    "Mock": (S3 + "mock.ozx", 31366244152, "dff57bc9aa75725b3eb547271e618c09-63"),
    "ZIKV": (S3 + "ZIKV.ozx", 30913744248, "a72041aa7e35670ebcf24277a8611713-62"),
    "HEK293T": (
        "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/287/S-BIAD1287/Files/mantis/figure_4.ome.zarr.zip",
        1047739156752,
        "f3f21ec910-61e7125962ac0",
    ),
}

# one at a time
index_lock = threading.Lock()


class Remote(io.RawIOBase):
    def __init__(self, key):
        self.key = key
        self.url, self.size, self.etag = SOURCES[key]
        self.pos = 0
        self.local = threading.local()
        self.folder = CACHE / key
        self.folder.mkdir(parents=True, exist_ok=True)
        self.records = {}
        with index_lock:
            self.z = zipfile.ZipFile(self)
        self.names = self.z.namelist()

    def tell(self):
        return self.pos

    def seek(self, n, whence=0):
        self.pos = [0, self.pos, self.size][whence] + n
        return self.pos

    # download one byte range
    def get(self, i, n):
        if not (0 <= i < i + n <= self.size and n <= 180000000):
            raise ValueError((i, n))
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        end = i + n - 1
        for attempt in range(4):
            try:
                with self.local.session.get(
                    self.url,
                    headers={
                        "Range": f"bytes={i}-{end}",
                        "If-Match": f'"{self.etag}"',
                        "Accept-Encoding": "identity",
                    },
                    stream=True,
                    timeout=(20, 90),
                ) as r:
                    r.raise_for_status()
                    # same file, right bytes
                    if (
                        r.status_code != 206
                        or r.headers["Content-Range"] != f"bytes {i}-{end}/{self.size}"
                        or int(r.headers["Content-Length"]) != n
                        or r.headers["ETag"].strip('"') != self.etag
                    ):
                        raise ValueError("the online archive changed or the server ignored the byte range")
                    b = r.content
                    if len(b) != n:
                        raise OSError("the download stopped early")
                    return b
            except (OSError, requests.RequestException):
                if attempt == 3:
                    raise
                # wait and retry
                time.sleep(2**attempt)

    # zip index, kept locally
    def read(self, n=-1):
        i = self.pos
        n = min(n if n >= 0 else self.size, self.size - i)
        if not n:
            return b""
        p = self.folder / f"index-{i}-{n}"
        if not p.exists():
            b = self.get(i, n)
            p.write_bytes(b)
        else:
            b = p.read_bytes()
        self.pos += len(b)
        self.records[p.name] = (i, len(b), hashlib.sha256(b).hexdigest())
        return b

    # one zipped file
    def member(self, name):
        import struct
        import zlib

        info = self.z.getinfo(name)
        start = info.header_offset
        # header first, then data
        head = self.get(start, 30)
        if head[:4] != b"PK\x03\x04":
            raise ValueError(name)
        skip = sum(struct.unpack_from("<HH", head, 26))
        data = self.get(start + 30 + skip, info.compress_size)
        if info.compress_type == 8:
            data = zlib.decompress(data, -15)
        if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
            raise ValueError("the checksum does not match for " + name)
        self.records[name] = (
            start + 30 + skip,
            len(data),
            hashlib.sha256(data).hexdigest(),
        )
        return data
