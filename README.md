# SplitGuard

A split auditor for overlap and adjacency leaks in tiled image datasets.

In the bundled 30-scene example, every randomly assigned test patch overlaps training data. Grouping by source removes all cross-split overlaps. The buffered alternative also clears the audit and drops 16,830 boundary patches.

## Quickstart

Compare random, source-grouped, and buffered splits on synthetic overlapping tiles.

```sh
uv sync --locked
uv run --locked splitguard demo
```

Run `bash run.sh` for checks followed by the demo.

[Cross-split geometry audit](src/splitguard/audit.py) · [Leakage and split tests](tests/test_splitguard.py)

## Demo output

![Leakage audit across random, source-grouped, and buffered image splits](docs/images/demo.png)

## The trap

Satellite and aerial datasets are made by cutting huge images into thousands
of overlapping patches. If those patches are then dealt into train and test at
random, a test patch shares most of its pixels with a training patch next to
it. The model has seen the answer. Reported accuracy rises, and none of it
transfers to a new scene.

It is easy to do by accident, and a paper that says only "we split the patches
randomly" cannot tell you whether it happened. `splitguard` checks.

## What it looks for

```mermaid
flowchart TD
    A[Patch CSV:<br/>id, source image, x, y, size, split] --> B[Bucket patches of each<br/>split on a grid, per image]
    B --> C[For each held-out patch,<br/>look only at nearby cells]
    C --> D{Shares pixels with a<br/>patch in the other split?}
    D -- yes --> E[OVERLAP]
    D -- no --> F{Within the margin,<br/>sharing context?}
    F -- yes --> G[ADJACENT]
    F -- no --> H[clear]
    A --> I[Also: duplicate ids, images<br/>in several splits, missing classes]
    E --> J[Report + exit status]
    G --> J
    H --> J
    I --> J
    J --> K[resplit: by source image<br/>or by block with a buffer]
```

The grid keeps it fast: about 29,000 patches are audited in well under a
second.

## See it

30 synthetic scenes, 28,830 patches (256 px wide, stepping 128 px), three ways
to split them:

```
1. random patch-by-patch split (20178 train, 4314 val, 4338 test)
  test vs train      4338     100%        0%             30
  verdict: LEAKS

2. split by source image (21142 train, 3844 val, 3844 test)
  test vs train      3844       0%        0%              0
  verdict: clean

3. split by block with a buffer (8400 train, 1800 val, 1800 test; 16830 patches dropped)
  test vs train      1800       0%        0%             27
  verdict: clean
```

Every test patch in the random split overlaps a training patch. That is not a
subtle effect: with 50% overlap and a 70% training share, essentially every
patch has a neighbour in train.

## Audit on handwritten images

Of 2,388 test crops assigned individually, 2,347 shared pixels with a training crop. Assigning whole source images to splits removed all cross-split overlaps while retaining every crop and all ten digit labels in each split.

| Manifest | Validation overlapping train | Test overlapping train | Test overlapping validation | Retained | Dropped by split |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random by crop | 2,415 / 2,458 | 2,347 / 2,388 | 1,207 / 2,388 | 16,149 | 0 |
| Grouped by source image | 0 / 2,429 | 0 / 2,424 | 0 / 2,424 | 16,149 | 0 |

The experiment reads 1,797 digit images from E. Alpaydin and C. Kaynak’s *Optical Recognition of Handwritten Digits* (1998). Each row of `optdigits.tes` is one 8×8 image. The manifest records the source row, top-left coordinates and inherited digit label for each nonblank 4×4 crop at stride 2. Both split strategies use seed 0. Counts measure held-out crops overlapping at least one counterpart, rather than counting every intersecting pair. The split assignments were constructed for this geometry test. The results do not assess UCI’s original train/test split or writer independence. [Dataset and CC BY 4.0 terms](https://doi.org/10.24432/C50P49)

Run `uv run --locked python examples/digits.py` from the repository root. The [experiment](examples/digits.py) downloads the archive, checks the input SHA-256 and audits both manifests through the CSV reader.

## Your data

A CSV with `patch_id,source,x,y,size,split` (and optionally `label`), where
`split` is `train`, `val` or `test`:

```bash
uv run splitguard audit patches.csv --margin 64 --strict       # exit 1 if it leaks
uv run splitguard resplit patches.csv --out fixed.csv --strategy source
uv run splitguard resplit patches.csv --out fixed.csv --strategy block --block 1024 --margin 64
```

`--strict` makes `audit` usable as a CI check on a dataset.

## Which fix

| Strategy | Guarantee | Cost |
|---|---|---|
| `source` | no image appears in two splits | needs many images; splits differ by scene |
| `block` | no overlap and nothing within `margin` px, but scenes are shared | throws away patches near block edges (about 58% in the demo) |

Block splitting keeps one scene in several splits, so it removes pixel and
context leakage but not scene-level similarity. Use `source` when you care
about generalising to a new scene, and pass `--disjoint-images` to audit that
too.

## Limits

- It checks geometry. It cannot see near-duplicate *content*: the same field
  photographed twice as two separate images will look unrelated.
- Rectangular, axis-aligned patches on a pixel grid. Geographic coordinates
  and rotated tiles need converting first.
- The margin is your judgement. How far context reaches depends on the model's
  receptive field.
- The demo data is synthetic. Numbers say how the tool behaves, not how any
  particular published dataset was split.

## Layout

```
src/splitguard/patches.py   Patch, geometry, CSV, synthetic scenes
src/splitguard/audit.py     grid-based leakage audit
src/splitguard/resplit.py   split by source and by buffered block
src/splitguard/cli.py       demo, audit, resplit
tests/                      20 tests
```

## Credit

Prompted by a read-through of a satellite fire-and-smoke detection paper that
splits image patches at random and uses an unvalidated language-model judge.
The paper's repository contains no code, so `splitguard` is written from
scratch around the leakage question alone. It makes no claim about whether
that paper's split actually leaked, only about how to check any patch split.

[MIT licence](LICENSE)
