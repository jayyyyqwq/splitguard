"""Find the ways a split lets information cross from train into test."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from splitguard.patches import Patch, overlaps, within_margin

# (held-out split, split it must stay clear of)
PAIRS = (("val", "train"), ("test", "train"), ("test", "val"))


@dataclass(frozen=True)
class PairReport:
    held_out: str
    against: str
    patches: int  # patches in the held-out split
    overlapping: int  # share pixels with a patch in the other split
    adjacent: int  # no shared pixels, but within the margin
    shared_sources: int  # source images that appear in both splits

    @property
    def overlap_rate(self) -> float:
        return self.overlapping / self.patches if self.patches else 0.0

    @property
    def adjacent_rate(self) -> float:
        return self.adjacent / self.patches if self.patches else 0.0


@dataclass(frozen=True)
class Audit:
    margin: int
    require_disjoint_images: bool  # also treat a shared source image as a leak
    pairs: tuple[PairReport, ...]
    duplicate_ids: int
    class_counts: dict[str, dict[str, int]]  # split -> label -> count
    missing_classes: dict[str, tuple[str, ...]]  # split -> labels it lacks

    @property
    def clean(self) -> bool:
        return self.duplicate_ids == 0 and all(self._pair_ok(p) for p in self.pairs)

    def _pair_ok(self, p: PairReport) -> bool:
        if p.overlapping or p.adjacent:
            return False
        return not (self.require_disjoint_images and p.shared_sources)


class _Grid:
    """Patches of one split bucketed by position, so neighbours are found fast."""

    def __init__(self, patches: list[Patch], cell: int) -> None:
        self.cell = cell
        self.cells: dict[tuple[str, int, int], list[Patch]] = defaultdict(list)
        for p in patches:
            self.cells[(p.source, p.x // cell, p.y // cell)].append(p)

    def nearby(self, p: Patch) -> list[Patch]:
        cx, cy = p.x // self.cell, p.y // self.cell
        found: list[Patch] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                found.extend(self.cells.get((p.source, cx + dx, cy + dy), []))
        return found


def audit_split(
    patches: list[Patch], margin: int = 64, require_disjoint_images: bool = False
) -> Audit:
    if margin < 0:
        raise ValueError("margin must be non-negative")
    if not patches or min(p.size for p in patches) <= 0:
        raise ValueError("need at least one patch, and every patch size must be positive")
    by_split: dict[str, list[Patch]] = {"train": [], "val": [], "test": []}
    for p in patches:
        by_split[p.split].append(p)

    biggest = max(p.size for p in patches)
    cell = biggest + margin  # a 3x3 block of cells then covers every patch within the margin
    grids = {name: _Grid(group, cell) for name, group in by_split.items()}

    reports = []
    for held, against in PAIRS:
        overlapping = adjacent = 0
        for p in by_split[held]:
            near = grids[against].nearby(p)
            if any(overlaps(p, q) for q in near):
                overlapping += 1
            elif any(within_margin(p, q, margin) for q in near):
                adjacent += 1
        shared = {p.source for p in by_split[held]} & {p.source for p in by_split[against]}
        reports.append(
            PairReport(held, against, len(by_split[held]), overlapping, adjacent, len(shared))
        )

    ids = [p.patch_id for p in patches]
    counts: dict[str, dict[str, int]] = {s: defaultdict(int) for s in by_split}
    for p in patches:
        if p.label:
            counts[p.split][p.label] += 1
    all_labels = {label for c in counts.values() for label in c}
    missing = {s: tuple(sorted(all_labels - set(c))) for s, c in counts.items() if by_split[s]}
    return Audit(
        margin=margin,
        require_disjoint_images=require_disjoint_images,
        pairs=tuple(reports),
        duplicate_ids=len(ids) - len(set(ids)),
        class_counts={s: dict(c) for s, c in counts.items()},
        missing_classes={s: m for s, m in missing.items() if m},
    )
