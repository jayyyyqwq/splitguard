"""Build splits that do not leak."""

from __future__ import annotations

import random
from dataclasses import replace

from splitguard.patches import Patch


def _assign_groups(
    groups: list[str], val: float, test: float, rng: random.Random
) -> dict[str, str]:
    """Shuffle groups and deal them out to splits by fraction."""
    if val < 0 or test < 0 or val + test >= 1:
        raise ValueError("val and test fractions must be >= 0 and sum to less than 1")
    shuffled = sorted(groups)
    rng.shuffle(shuffled)
    n_test, n_val = round(len(shuffled) * test), round(len(shuffled) * val)
    for name, fraction, count in (("test", test, n_test), ("val", val, n_val)):
        if fraction > 0 and count == 0:
            raise ValueError(
                f"{len(shuffled)} groups are too few to give the {name} split any "
                f"(fraction {fraction}); use more images or a larger fraction"
            )
    out = {}
    for i, g in enumerate(shuffled):
        out[g] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return out


def split_by_source(
    patches: list[Patch], val: float = 0.15, test: float = 0.15, seed: int = 0
) -> list[Patch]:
    """Keep every patch of an image in one split. Strongest guarantee; needs
    enough images to fill all three splits."""
    rng = random.Random(seed)
    assign = _assign_groups(sorted({p.source for p in patches}), val, test, rng)
    return [replace(p, split=assign[p.source]) for p in patches]


def split_by_block(
    patches: list[Patch],
    block: int = 1024,
    margin: int = 64,
    val: float = 0.15,
    test: float = 0.15,
    seed: int = 0,
) -> tuple[list[Patch], int]:
    """Split inside each image: cut it into square blocks, deal blocks to splits,
    and drop every patch that comes within ``margin`` of a block edge.

    Two patches kept in different blocks are then more than ``margin`` apart, so
    nothing overlaps and nothing is adjacent. Returns the kept patches and how
    many were dropped.
    """
    biggest = max(p.size for p in patches)
    if margin < 1:
        raise ValueError("margin must be at least 1 pixel for a block split to be separated")
    if block < biggest + 2 * margin:
        raise ValueError(f"block must be at least size + 2*margin = {biggest + 2 * margin}")

    rng = random.Random(seed)
    blocks = sorted({(p.source, p.x // block, p.y // block) for p in patches})
    assign = _assign_groups([f"{s}|{bx}|{by}" for s, bx, by in blocks], val, test, rng)

    kept: list[Patch] = []
    for p in patches:
        bx, by = p.x // block, p.y // block
        left, top = bx * block, by * block
        fits = (
            p.x >= left + margin
            and p.y >= top + margin
            and p.x + p.size <= left + block - margin
            and p.y + p.size <= top + block - margin
        )
        if fits:
            kept.append(replace(p, split=assign[f"{p.source}|{bx}|{by}"]))
    return kept, len(patches) - len(kept)
