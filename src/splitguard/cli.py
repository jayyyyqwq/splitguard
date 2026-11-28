"""Command line: ``splitguard demo``, ``audit`` and ``resplit``."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from splitguard.audit import Audit, audit_split
from splitguard.patches import Patch, read_csv, synthetic_patches, write_csv
from splitguard.resplit import split_by_block, split_by_source


def format_audit(a: Audit, title: str) -> str:
    lines = [
        title,
        f"  {'held out vs':<14} {'patches':>8} {'overlap':>9} {'adjacent':>9}"
        f" {'shared images':>14}",
    ]
    for p in a.pairs:
        lines.append(
            f"  {p.held_out + ' vs ' + p.against:<14} {p.patches:>8} "
            f"{p.overlap_rate:>8.0%} {p.adjacent_rate:>9.0%} {p.shared_sources:>14}"
        )
    if a.duplicate_ids:
        lines.append(f"  {a.duplicate_ids} duplicate patch ids")
    for split, labels in a.missing_classes.items():
        lines.append(f"  {split} has no examples of: {', '.join(labels)}")
    lines.append("  verdict: " + ("clean" if a.clean else "LEAKS"))
    return "\n".join(lines)


def split_sizes(patches: list[Patch]) -> str:
    c = Counter(p.split for p in patches)
    return ", ".join(f"{c[s]} {s}" for s in ("train", "val", "test"))


def run_demo() -> None:
    patches = synthetic_patches()
    print(
        f"{len({p.source for p in patches})} images cut into {len(patches)} overlapping patches\n"
    )
    print(
        format_audit(
            audit_split(patches), "1. random patch-by-patch split (" + split_sizes(patches) + ")"
        )
    )

    by_source = split_by_source(patches)
    print(
        "\n"
        + format_audit(
            audit_split(by_source, require_disjoint_images=True),
            "2. split by source image (" + split_sizes(by_source) + ")",
        )
    )

    by_block, dropped = split_by_block(patches)
    print(
        "\n"
        + format_audit(
            audit_split(by_block),
            f"3. split by block with a buffer ({split_sizes(by_block)}; {dropped} patches dropped)",
        )
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="splitguard", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="show a leaking split and two fixes on synthetic data")

    a = sub.add_parser("audit", help="audit a patch CSV for leakage")
    a.add_argument("csv", type=Path)
    a.add_argument(
        "--margin", type=int, default=64, help="pixels of context that count as adjacent"
    )
    a.add_argument("--strict", action="store_true", help="exit with status 1 if anything leaks")
    a.add_argument(
        "--disjoint-images",
        action="store_true",
        help="also count a source image shared between splits as a leak",
    )

    r = sub.add_parser("resplit", help="write a leak-free split")
    r.add_argument("csv", type=Path)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--strategy", choices=("source", "block"), default="source")
    r.add_argument("--block", type=int, default=1024)
    r.add_argument("--margin", type=int, default=64)
    r.add_argument("--val", type=float, default=0.15)
    r.add_argument("--test", type=float, default=0.15)
    r.add_argument("--seed", type=int, default=0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (ValueError, OSError) as e:
        print(f"splitguard: {e}", file=sys.stderr)
        return 1


def run(args: argparse.Namespace) -> int:
    if args.command == "demo":
        run_demo()
        return 0

    patches = read_csv(args.csv)
    if args.command == "audit":
        report = audit_split(patches, args.margin, args.disjoint_images)
        print(format_audit(report, f"{args.csv} ({split_sizes(patches)})"))
        return 1 if args.strict and not report.clean else 0

    if args.strategy == "source":
        result, dropped = split_by_source(patches, args.val, args.test, args.seed), 0
    else:
        result, dropped = split_by_block(
            patches, args.block, args.margin, args.val, args.test, args.seed
        )
    write_csv(args.out, result)
    print(f"wrote {args.out}: {split_sizes(result)}; {dropped} patches dropped")
    disjoint = args.strategy == "source"
    print(format_audit(audit_split(result, args.margin, disjoint), "re-audit of the new split"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
