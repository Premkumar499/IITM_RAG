"""Tests for atomic commits, interrupted writes, corrupt checkpoints, changed sources, and resume."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.extraction.config import BBOX_SPACE, ExtractionConfig
from src.extraction.contracts import IncompatibleCheckpointError, inspect_run
from src.extraction.storage import (
    build_manifest,
    commit_page,
    is_page_checkpoint_valid,
    page_dir,
    rebuild_aggregates,
    verify_manifest_for_resume,
    write_manifest,
)


def _sample_page_payload(doc_id: str, pdf_page: int, crop_rel: str | None = None) -> dict[str, object]:
    return {
        "document_id": doc_id,
        "filename": "report.pdf",
        "relative_path": "report.pdf",
        "page_index": pdf_page - 1,
        "pdf_page": pdf_page,
        "printed_page": str(pdf_page),
        "width_pt": 595.0,
        "height_pt": 842.0,
        "rotation_deg": 0,
        "routes": ["native_text", "layout"],
        "status": "complete",
        "reason": None,
        "elapsed_ms": 12.5,
        "regions": [],
        "evidence": [
            {
                "evidence_id": f"{doc_id}-p{pdf_page:04d}-r01-txt001",
                "document_id": doc_id,
                "filename": "report.pdf",
                "pdf_page": pdf_page,
                "printed_page": str(pdf_page),
                "region_id": "r01",
                "type": "text_block",
                "raw_text": "Sample extracted text",
                "bbox": [50.0, 50.0, 200.0, 80.0],
                "bbox_space": BBOX_SPACE,
                "location_precision": "word",
                "crop_path": crop_rel,
                "method": "native_text",
                "verification_status": "extracted",
            }
        ],
        "errors": [],
    }


def test_checkpoint_validation_handles_interruption_corruption_and_hash_change(tmp_path: Path) -> None:
    run_dir = tmp_path / "run1"
    cfg = ExtractionConfig()
    fp = cfg.compute_fingerprint()

    commit_page(run_dir, "doc1", 1, _sample_page_payload("doc1", 1), fp, "sha_orig")
    assert is_page_checkpoint_valid(run_dir, "doc1", 1, fp, "sha_orig") is True

    # Changed source hash invalidates checkpoint.
    assert is_page_checkpoint_valid(run_dir, "doc1", 1, fp, "sha_modified") is False

    # Interrupted write: page_result.json without committed.ok is invalid.
    p2 = page_dir(run_dir, "doc1", 2)
    p2.mkdir(parents=True, exist_ok=True)
    (p2 / "page_result.json").write_text(json.dumps(_sample_page_payload("doc1", 2)), encoding="utf-8")
    assert is_page_checkpoint_valid(run_dir, "doc1", 2, fp, "sha_orig") is False

    # Corrupt JSON invalidates checkpoint cleanly.
    commit_page(run_dir, "doc1", 3, _sample_page_payload("doc1", 3), fp, "sha_orig")
    (page_dir(run_dir, "doc1", 3) / "page_result.json").write_text("{corrupt", encoding="utf-8")
    assert is_page_checkpoint_valid(run_dir, "doc1", 3, fp, "sha_orig") is False


def test_missing_crop_invalidates_checkpoint_and_rebuild(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_crop"
    cfg = ExtractionConfig()
    fp = cfg.compute_fingerprint()

    crop_rel = "pages/doc1/0001/r01.png"
    crop_file = run_dir / crop_rel
    crop_file.parent.mkdir(parents=True, exist_ok=True)
    crop_file.write_bytes(b"PNG")

    commit_page(run_dir, "doc1", 1, _sample_page_payload("doc1", 1, crop_rel=crop_rel), fp, "sha1")
    assert is_page_checkpoint_valid(run_dir, "doc1", 1, fp, "sha1") is True

    crop_file.unlink()
    assert is_page_checkpoint_valid(run_dir, "doc1", 1, fp, "sha1") is False
    with pytest.raises(FileNotFoundError):
        rebuild_aggregates(run_dir)


def test_rebuild_aggregates_is_deterministic_and_rejects_incompatible_resume(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_rebuild"
    cfg1 = ExtractionConfig(device="cpu")
    fp = cfg1.compute_fingerprint()

    commit_page(run_dir, "doc1", 2, _sample_page_payload("doc1", 2), fp, "sha1")
    commit_page(run_dir, "doc1", 1, _sample_page_payload("doc1", 1), fp, "sha1")
    paths = rebuild_aggregates(run_dir)

    ev_lines = [json.loads(ln) for ln in paths["evidence"].read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [ev["pdf_page"] for ev in ev_lines] == [1, 2]

    # Rebuild again: no duplicate records appended.
    rebuild_aggregates(run_dir)
    ev_lines_again = [json.loads(ln) for ln in paths["evidence"].read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(ev_lines_again) == 2

    from src.extraction.contracts import ValidatedInputs

    manifest = build_manifest(
        run_id="run_rebuild",
        validated_inputs=ValidatedInputs(None, {}, [], {}),
        config=cfg1,
        models_info={},
    )
    manifest["expected_page_count"] = 2
    write_manifest(run_dir, manifest)
    assert inspect_run(run_dir)["status"] == "completed"

    # Changed backend cannot silently resume the same run.
    cfg2 = ExtractionConfig(layout_backend="pp_structure_v3")
    with pytest.raises(IncompatibleCheckpointError):
        verify_manifest_for_resume(run_dir, cfg2)
