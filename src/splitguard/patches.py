"""Patches of large images, their split, and a synthetic dataset to practise on."""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path

SPLITS = ("train", "val", "test")
COLUMNS = ("patch_id", "source", "x", "y", "size", "split", "label")


@dataclass(frozen=True)
class Patch:
    patch_id: str
    source: str  # the large image the patch was cut from
    x: int  # top-left corner, pixels
    y: int
    size: int  # square side, pixels
    split: str
    label: str = ""


def gaps(a: Patch, b: Patch) -> tuple[int, int]:
    """Horizontal and vertical gap between two patches of the same image.
    A negative number means they overlap along that axis."""
    dx = max(a.x, b.x) - min(a.x + a.size, b.x + b.size)
    dy = max(a.y, b.y) - min(a.y + a.size, b.y + b.size)
    return dx, dy


def overlaps(a: Patch, b: Patch) -> bool:
    dx, dy = gaps(a, b)
    return dx < 0 and dy < 0


def within_margin(a: Patch, b: Patch, margin: int) -> bool:
    """Close enough to share context, without sharing pixels."""
    dx, dy = gaps(a, b)
    return not (dx < 0 and dy < 0) and dx <= margin and dy <= margin


def read_csv(path: Path) -> list[Patch]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in COLUMNS[:6] if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
        patches = []
        for line, row in enumerate(reader, start=2):
            if row["split"] not in SPLITS:
                raise ValueError(f"{path} line {line}: split must be one of {SPLITS}")
            try:
                patches.append(
                    Patch(
                        row["patch_id"],
                        row["source"],
                        int(row["x"]),
                        int(row["y"]),
                        int(row["size"]),
                        row["split"],
                        row.get("label") or "",
                    )
                )
            except (ValueError, TypeError) as e:
                raise ValueError(f"{path} line {line}: bad or missing value ({e})") from e
            if patches[-1].size <= 0:
                raise ValueError(f"{path} line {line}: size must be positive")
    if not patches:
        raise ValueError(f"{path} has no patches")
    return patches


def write_csv(path: Path, patches: list[Patch]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for p in patches:
            w.writerow([p.patch_id, p.source, p.x, p.y, p.size, p.split, p.label])


def synthetic_patches(
    images: int = 30,
    image_size: int = 4096,
    size: int = 256,
    stride: int = 128,
    seed: int = 0,
) -> list[Patch]:
    """Overlapping windows cut from large images, each with a blob of 'fire' in
    it, then assigned to train/val/test at random, patch by patch. This is the
    naive split that leaks."""
    rng = random.Random(seed)
    patches: list[Patch] = []
    for i in range(images):
        source = f"scene-{i:03d}"
        cx, cy = rng.uniform(0, image_size), rng.uniform(0, image_size)
        radius = rng.uniform(300, 900)
        for y in range(0, image_size - size + 1, stride):
            for x in range(0, image_size - size + 1, stride):
                mid_x, mid_y = x + size / 2, y + size / 2
                label = "fire" if math.hypot(mid_x - cx, mid_y - cy) < radius else "clear"
                r = rng.random()
                split = "train" if r < 0.70 else "val" if r < 0.85 else "test"
                patches.append(Patch(f"{source}_{x}_{y}", source, x, y, size, split, label))
    return patches
