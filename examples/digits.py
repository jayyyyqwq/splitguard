"""Audit a reproducible crop manifest derived from the UCI optical digits images."""

import csv
import hashlib
import io
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from splitguard.audit import audit_split
from splitguard.patches import Patch, read_csv, write_csv
from splitguard.resplit import split_by_source

URL = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
SHA256 = "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8"


def manifest() -> list[Patch]:
    with urlopen(URL, timeout=30) as response, ZipFile(io.BytesIO(response.read())) as archive:
        raw = archive.read("optdigits.tes")
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("UCI input checksum changed")
    rng = random.Random(0)
    patches = []
    for index, row in enumerate(csv.reader(raw.decode("ascii").splitlines())):
        pixels = list(map(int, row[:-1]))
        if len(pixels) != 64:
            raise ValueError("Expected an 8 by 8 image")
        source = f"optdigits.tes-{index}"
        for y in (0, 2, 4):
            for x in (0, 2, 4):
                if not any(any(pixels[i * 8 + x : i * 8 + x + 4]) for i in range(y, y + 4)):
                    continue
                split = rng.choices(("train", "val", "test"), weights=(70, 15, 15))[0]
                patches.append(Patch(f"{source}-{x}-{y}", source, x, y, 4, split, row[-1]))
    return patches


def main() -> None:
    original = manifest()
    with TemporaryDirectory() as directory:
        for name, patches in (("random", original), ("grouped", split_by_source(original))):
            path = Path(directory) / f"{name}.csv"
            write_csv(path, patches)
            report = audit_split(read_csv(path), margin=0, require_disjoint_images=True)
            print(name, "retained", len(patches), "dropped", len(original) - len(patches))
            for pair in report.pairs:
                print(pair.held_out, "vs", pair.against, pair.overlapping, "/", pair.patches)
            print("missing classes", report.missing_classes, "clean", report.clean)


if __name__ == "__main__":
    main()
