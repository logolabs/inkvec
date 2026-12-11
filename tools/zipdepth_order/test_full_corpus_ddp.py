"""CPU regressions for the full-corpus loader; no cluster or teacher required."""
import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from prepare_svgs import compute_family_id
from train_full_corpus_ddp import gather_rank_svg_records, load_leakage_guards
from vello_zerodisk import derive_svg_labels_from_op_coverage_gpu


def test_visibility_ignores_hidden_edges_but_keeps_visible_mixes_uncertain():
    # Columns: buried straw edge, mixed cup edge, uncovered straw edge,
    # clean background, cup behind two individually faint foreground layers.
    coverage = torch.tensor([
        [[96, 255, 96, 0, 255]],      # straw
        [[255, 160, 0, 0, 255]],      # cup
        [[0, 0, 0, 0, 10]],           # faint foreground layer
        [[0, 0, 0, 0, 10]],
    ], dtype=torch.uint8)
    labels = derive_svg_labels_from_op_coverage_gpu(coverage, min_overlap_px=1)
    assert labels["owner_id"].tolist() == [[1, 1, -1, -1, 1]]
    assert labels["valid_mask"].tolist() == [[True, False, False, True, False]]
    assert labels["visible_masks"][1, 0, 0]
    assert list(zip(labels["struct_i"].tolist(), labels["struct_j"].tolist())) == [(0, 1)]


def svg(x, color="red"):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
            f'<rect x="{x}" y="0" width="40" height="40" fill="{color}"/>'
            '<circle cx="32" cy="32" r="20" fill="blue"/></svg>')


def test_corpus_excludes_recolored_holdout_and_partitions_every_row(tmp_path):
    heldout = svg(1)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({
        "split": "val", "source_hash": hashlib.sha256(heldout.encode()).hexdigest(),
        "family_id": compute_family_id(heldout, source_name="svg-icons"),
    }) + "\n", encoding="utf-8")
    values = [heldout, svg(1, "green"), svg(2), svg(3), svg(4), svg(2)]
    pq.write_table(pa.table({"Filename": [f"{i}.svg" for i in range(len(values))],
                            "Svg": values, "n_elements": [2] * len(values)}),
                   tmp_path / "svg-icons.kept.parquet")
    ranks = [gather_rank_svg_records(r, 2, tmp_path, manifest) for r in range(2)]
    assert [n for _, n in ranks] == [3, 3]
    records = [rec for rows, _ in ranks for rec in rows]
    assert {rec["svg_text"] for rec in records} == {svg(2), svg(3), svg(4)}
    assert len({rec["source_hash"] for rec in records}) == 3
    assert all("::geom_" in rec["family_id"] for rec in records)


def test_missing_manifest_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError, match="Held-out manifest"):
        load_leakage_guards(tmp_path / "missing.jsonl")


def test_conflicting_manifest_train_family_is_excluded(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    records = [{"split": "test", "family_id": "svg-icons::geom_abc", "source_hash": "a"},
               {"split": "train", "family_id": "svg-icons::geom_abc", "source_hash": "b"}]
    manifest.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    assert gather_rank_svg_records(0, 1, tmp_path, manifest) == ([], 0)


def test_parquet_is_read_in_batches(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("", encoding="utf-8")
    pq.write_table(pa.table({"Filename": ["x.svg"], "Svg": [svg(5)], "n_elements": [2]}),
                   tmp_path / "svg-icons.kept.parquet")
    def forbidden(*args, **kwargs):
        raise AssertionError("Must not materialize a complete parquet table")
    monkeypatch.setattr(pq, "read_table", forbidden)
    records, count = gather_rank_svg_records(0, 1, tmp_path, manifest)
    assert count == len(records) == 1
