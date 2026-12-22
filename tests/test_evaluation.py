"""Tests for automated acceptance checks and reproducibility comparison."""

from __future__ import annotations

from pathlib import Path

from src.inspection.config import InspectionConfig
from src.inspection.evaluation import (
    compare_runs_reproducibility,
    evaluate_corpus,
    validate_inventory,
)
from src.inspection.pdf_inspector import inspect_corpus
from tests.conftest import build_text_pdf


def test_reproducibility_check_passes_for_identical_corpus(tmp_path: Path) -> None:
    build_text_pdf(
        tmp_path / "doc.pdf",
        [["Standard prose paragraph with more than fifty characters of text content."]],
    )
    cfg = InspectionConfig(
        input_dir=tmp_path,
        output_dir=tmp_path / "out",
        expected_reference_pdfs=1,
        expected_reference_pages=1,
    )
    run_a = inspect_corpus(cfg, write_output=False, run_evaluation=False)
    run_b = inspect_corpus(cfg, write_output=False, run_evaluation=False)

    repro = compare_runs_reproducibility(run_a, run_b)
    assert repro["status"] == "PASS"

    report = evaluate_corpus(
        run_id=run_a["run_id"],
        documents=run_a["documents"],
        pages=run_a["pages"],
        config=cfg,
        second_run=run_b,
    )
    assert report["overall_status"] == "PASS_WITH_PENDING"
    assert report["counts"]["fail"] == 0


def test_validate_inventory_detects_missing_and_duplicate_pages() -> None:
    docs = [
        {
            "document_id": "doc__1234",
            "relative_path": "doc.pdf",
            "page_count": 2,
            "status": "inspected",
            "sha256": "abc",
            "sha256_after": "abc",
            "source_integrity_ok": True,
        }
    ]
    pages = [
        {
            "page_id": "doc__1234:p0001",
            "document_id": "doc__1234",
            "page_index": 0,
            "pdf_page": 1,
            "status": "inspected",
            "geometry": {"width_pt": 600.0, "height_pt": 800.0},
            "routes": ["native_text", "layout"],
            "reason_codes": ["native_text_present"],
            "pending_checks": [],
        },
        {
            "page_id": "doc__1234:p0001",
            "document_id": "doc__1234",
            "page_index": 0,
            "pdf_page": 1,
            "status": "inspected",
            "geometry": {"width_pt": 600.0, "height_pt": 800.0},
            "routes": ["native_text", "layout"],
            "reason_codes": ["native_text_present"],
            "pending_checks": [],
        },
    ]
    checks = {c["check"]: c for c in validate_inventory(docs, pages, InspectionConfig(expected_reference_pdfs=None, expected_reference_pages=None))}
    assert checks["page_integrity"]["status"] == "FAIL"


def test_validate_inventory_detects_unexpected_page_number() -> None:
    docs = [
        {
            "document_id": "doc__1234",
            "relative_path": "doc.pdf",
            "page_count": 1,
            "status": "inspected",
            "sha256": "abc",
            "sha256_after": "abc",
            "source_integrity_ok": True,
        }
    ]
    pages = [
        {
            "page_id": "doc__1234:p0002",
            "document_id": "doc__1234",
            "page_index": 1,
            "pdf_page": 2,
            "status": "inspected",
            "geometry": {"width_pt": 600.0, "height_pt": 800.0},
            "routes": ["native_text", "layout"],
            "reason_codes": ["native_text_present"],
            "pending_checks": [],
        }
    ]
    checks = {
        c["check"]: c
        for c in validate_inventory(
            docs, pages, InspectionConfig(expected_reference_pdfs=None, expected_reference_pages=None)
        )
    }
    assert checks["page_integrity"]["status"] == "FAIL"
    assert checks["page_integrity"]["observed"]["documents_with_unexpected_pages"] == 1
