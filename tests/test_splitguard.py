import pytest

from splitguard.audit import audit_split
from splitguard.cli import main
from splitguard.patches import (
    Patch,
    gaps,
    overlaps,
    read_csv,
    synthetic_patches,
    within_margin,
    write_csv,
)
from splitguard.resplit import split_by_block, split_by_source


def patch(x: int, y: int, split: str, source: str = "a", size: int = 100, pid: str = "") -> Patch:
    return Patch(pid or f"{source}_{x}_{y}", source, x, y, size, split, "fire")


SMALL = synthetic_patches(images=12, image_size=2048, size=256, stride=128, seed=1)


def test_geometry_overlap_touch_and_gap() -> None:
    a = patch(0, 0, "train")
    assert overlaps(a, patch(50, 50, "test"))
    assert not overlaps(a, patch(100, 0, "test")), "touching edges share no pixels"
    assert gaps(a, patch(130, 0, "test")) == (30, -100)
    assert within_margin(a, patch(130, 0, "test"), 40)
    assert not within_margin(a, patch(130, 0, "test"), 20)
    assert not within_margin(a, patch(50, 50, "test"), 40), "overlap is not 'adjacent'"
    assert not within_margin(a, patch(300, 300, "test"), 40)


def test_audit_counts_overlap_adjacent_and_clear_patches() -> None:
    patches = [
        patch(0, 0, "train"),
        patch(50, 0, "test", pid="t1"),  # overlaps the train patch
        patch(130, 0, "test", pid="t2"),  # 30 px away
        patch(900, 900, "test", pid="t3"),  # far away
    ]
    report = audit_split(patches, margin=40)
    pair = next(p for p in report.pairs if (p.held_out, p.against) == ("test", "train"))
    assert (pair.patches, pair.overlapping, pair.adjacent) == (3, 1, 1)
    assert pair.overlap_rate == pytest.approx(1 / 3)
    assert not report.clean


def test_different_images_never_interact_but_are_reported_as_shared_when_they_are() -> None:
    patches = [patch(0, 0, "train", source="a"), patch(0, 0, "test", source="b")]
    report = audit_split(patches)
    assert report.clean
    shared = [patch(0, 0, "train", source="a"), patch(5000, 5000, "test", source="a")]
    assert audit_split(shared).clean
    assert not audit_split(shared, require_disjoint_images=True).clean


def test_grid_search_finds_neighbours_across_cell_boundaries() -> None:
    # 99 px and 101 px: same neighbourhood, different grid cells.
    patches = [patch(99, 0, "train"), patch(201, 0, "test")]  # gap of 2 px
    report = audit_split(patches, margin=5)
    pair = next(p for p in report.pairs if p.held_out == "test" and p.against == "train")
    assert pair.adjacent == 1


def test_duplicate_ids_and_missing_classes_are_reported() -> None:
    patches = [
        Patch("same", "a", 0, 0, 10, "train", "fire"),
        Patch("same", "b", 0, 0, 10, "test", "clear"),
    ]
    report = audit_split(patches)
    assert report.duplicate_ids == 1 and not report.clean
    assert report.missing_classes["train"] == ("clear",)
    assert report.missing_classes["test"] == ("fire",)


def test_negative_margin_rejected() -> None:
    with pytest.raises(ValueError):
        audit_split(SMALL, margin=-1)


def test_random_patch_split_leaks_heavily() -> None:
    report = audit_split(SMALL)
    test_vs_train = next(p for p in report.pairs if (p.held_out, p.against) == ("test", "train"))
    assert test_vs_train.overlap_rate > 0.9 and not report.clean


def test_split_by_source_is_clean_and_keeps_every_patch() -> None:
    result = split_by_source(SMALL, seed=2)
    assert len(result) == len(SMALL)
    assert audit_split(result, require_disjoint_images=True).clean
    assert {p.split for p in result} == {"train", "val", "test"}


def test_split_by_source_is_repeatable_and_validates() -> None:
    assert split_by_source(SMALL, seed=3) == split_by_source(SMALL, seed=3)
    with pytest.raises(ValueError):
        split_by_source(SMALL, val=0.6, test=0.5)


def test_split_by_block_guarantees_no_overlap_or_adjacency() -> None:
    result, dropped = split_by_block(SMALL, block=1024, margin=64, seed=4)
    assert dropped > 0 and len(result) + dropped == len(SMALL)
    report = audit_split(result, margin=64)
    assert report.clean
    assert {p.split for p in result} == {"train", "val", "test"}


def test_block_guarantee_fails_if_audited_with_a_wider_margin_than_used() -> None:
    result, _ = split_by_block(SMALL, block=1024, margin=16, seed=4)
    assert audit_split(result, margin=16).clean
    assert not audit_split(result, margin=400).clean


def test_split_by_block_rejects_a_block_that_is_too_small() -> None:
    with pytest.raises(ValueError):
        split_by_block(SMALL, block=300, margin=64)


def test_csv_round_trip_and_errors(tmp_path) -> None:
    path = tmp_path / "p.csv"
    write_csv(path, SMALL[:5])
    assert read_csv(path) == SMALL[:5]

    bad_split = tmp_path / "bad.csv"
    bad_split.write_text("patch_id,source,x,y,size,split\np,a,0,0,10,holdout\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_csv(bad_split)
    no_col = tmp_path / "nocol.csv"
    no_col.write_text("patch_id,source\np,a\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_csv(no_col)
    not_int = tmp_path / "int.csv"
    not_int.write_text("patch_id,source,x,y,size,split\np,a,zero,0,10,train\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_csv(not_int)
    empty = tmp_path / "empty.csv"
    empty.write_text("patch_id,source,x,y,size,split\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_csv(empty)


def test_cli_audit_strict_exit_codes_and_resplit(tmp_path, capsys) -> None:
    leaky = tmp_path / "leaky.csv"
    write_csv(leaky, SMALL)
    assert main(["audit", str(leaky)]) == 0
    assert main(["audit", str(leaky), "--strict"]) == 1
    assert "LEAKS" in capsys.readouterr().out

    fixed = tmp_path / "fixed.csv"
    assert main(["resplit", str(leaky), "--out", str(fixed), "--strategy", "source"]) == 0
    assert main(["audit", str(fixed), "--strict", "--disjoint-images"]) == 0

    blocks = tmp_path / "blocks.csv"
    assert main(["resplit", str(leaky), "--out", str(blocks), "--strategy", "block"]) == 0
    assert main(["audit", str(blocks), "--strict"]) == 0


def test_cli_demo(capsys) -> None:
    assert main(["demo"]) == 0
    assert "random patch-by-patch split" in capsys.readouterr().out


def test_csv_with_bom_zero_size_and_short_rows(tmp_path) -> None:
    bom = tmp_path / "bom.csv"
    bom.write_bytes(b"\xef\xbb\xbfpatch_id,source,x,y,size,split\np,a,0,0,10,train\n")
    assert read_csv(bom)[0].patch_id == "p"

    zero = tmp_path / "zero.csv"
    zero.write_text("patch_id,source,x,y,size,split\np,a,0,0,0,train\n", encoding="utf-8")
    with pytest.raises(ValueError, match="size must be positive"):
        read_csv(zero)

    short = tmp_path / "short.csv"
    short.write_text("patch_id,source,split,x,y,size\np,a,train,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        read_csv(short)


def test_too_few_images_for_the_requested_splits_is_an_error() -> None:
    three_images = synthetic_patches(images=3, image_size=1024, size=256, stride=256, seed=0)
    with pytest.raises(ValueError, match="too few"):
        split_by_source(three_images)
    assert split_by_source(three_images, val=0.0, test=0.34)  # one test image is fine


def test_block_split_needs_a_positive_margin() -> None:
    with pytest.raises(ValueError, match="margin"):
        split_by_block(SMALL, block=1024, margin=0)


def test_audit_refuses_empty_or_zero_size_input() -> None:
    with pytest.raises(ValueError):
        audit_split([])
    with pytest.raises(ValueError):
        audit_split([Patch("p", "a", 0, 0, 0, "train")])


def test_cli_reports_errors_without_a_traceback(tmp_path, capsys) -> None:
    assert main(["audit", str(tmp_path / "missing.csv")]) == 1
    assert "splitguard:" in capsys.readouterr().err
