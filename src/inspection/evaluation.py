"""Automated acceptance checks, reproducibility validation, and CLI evaluator."""

from __future__ import annotations

import argparse
import json
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.inspection.config import InspectionConfig
from src.inspection.pdf_inspector import _atomic_write_text, _format_json


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_inventory(
    documents: Sequence[Mapping[str, Any]],
    pages: Sequence[Mapping[str, Any]],
    config: InspectionConfig | None = None,
) -> list[dict[str, Any]]:
    """Run automated Phase 1 acceptance checks over document and page records."""
    cfg = config or InspectionConfig()
    checks: list[dict[str, Any]] = []

    docs_by_id = {str(d["document_id"]): d for d in documents}
    opened_docs = [d for d in documents if d.get("status") != "failed"]
    failed_docs = [d for d in documents if d.get("status") == "failed"]
    expected_page_total = sum(int(d.get("page_count") or 0) for d in opened_docs)

    # 1. Dataset coverage
    coverage_failures: list[str] = []
    if len(documents) == 0:
        coverage_failures.append("No PDF documents discovered.")
    if failed_docs:
        coverage_failures.append(
            f"{len(failed_docs)} document(s) failed to open: {[d['relative_path'] for d in failed_docs]}"
        )
    if len(pages) != expected_page_total:
        coverage_failures.append(
            f"Observed page record count ({len(pages)}) != sum of opened page counts ({expected_page_total})."
        )
    if cfg.expected_reference_pdfs is not None and len(documents) != cfg.expected_reference_pdfs:
        coverage_failures.append(
            f"Reference PDF count mismatch: expected {cfg.expected_reference_pdfs}, observed {len(documents)}."
        )
    if cfg.expected_reference_pages is not None and len(pages) != cfg.expected_reference_pages:
        coverage_failures.append(
            f"Reference page count mismatch: expected {cfg.expected_reference_pages}, observed {len(pages)}."
        )

    checks.append(
        {
            "check": "dataset_coverage",
            "status": "PASS" if not coverage_failures else "FAIL",
            "expected": {
                "opened_equals_discovered": True,
                "page_records_equal_sum_of_page_counts": expected_page_total,
                "reference_pdfs": cfg.expected_reference_pdfs,
                "reference_pages": cfg.expected_reference_pages,
            },
            "observed": {
                "discovered_pdfs": len(documents),
                "opened_pdfs": len(opened_docs),
                "failed_pdfs": len(failed_docs),
                "page_records": len(pages),
            },
            "failures": coverage_failures,
        }
    )

    # 2. Page integrity: unique (document_id, pdf_page), 1..page_count present for every opened doc.
    seen_pairs: set[tuple[str, int]] = set()
    duplicate_pairs: list[tuple[str, int]] = []
    pages_by_doc: dict[str, set[int]] = {}
    for page in pages:
        doc_id = str(page.get("document_id"))
        pdf_page = int(page.get("pdf_page") or 0)
        pair = (doc_id, pdf_page)
        if pair in seen_pairs:
            duplicate_pairs.append(pair)
        seen_pairs.add(pair)
        pages_by_doc.setdefault(doc_id, set()).add(pdf_page)

    missing_pages: list[str] = []
    unexpected_pages: list[str] = []
    for doc in opened_docs:
        doc_id = str(doc["document_id"])
        expected_set = set(range(1, int(doc["page_count"]) + 1))
        observed_set = pages_by_doc.get(doc_id, set())
        diff = sorted(expected_set - observed_set)
        extra = sorted(observed_set - expected_set)
        if diff:
            missing_pages.append(f"{doc['relative_path']}: missing pages {diff[:10]}")
        if extra:
            unexpected_pages.append(f"{doc['relative_path']}: unexpected pages {extra[:10]}")

    integrity_failures: list[str] = []
    if duplicate_pairs:
        integrity_failures.append(f"Duplicate (document_id, pdf_page) pairs: {duplicate_pairs[:10]}")
    if missing_pages:
        integrity_failures.extend(missing_pages)
    if unexpected_pages:
        integrity_failures.extend(unexpected_pages)

    checks.append(
        {
            "check": "page_integrity",
            "status": "PASS" if not integrity_failures else "FAIL",
            "expected": "Unique (document_id, pdf_page) pairs covering 1..page_count per opened PDF",
            "observed": {
                "unique_pairs": len(seen_pairs),
                "duplicate_pair_count": len(duplicate_pairs),
                "documents_with_missing_pages": len(missing_pages),
                "documents_with_unexpected_pages": len(unexpected_pages),
            },
            "failures": integrity_failures,
        }
    )

    # 3. Metadata validity
    metadata_failures: list[str] = []
    for page in pages:
        doc_id = str(page.get("document_id"))
        if doc_id not in docs_by_id:
            metadata_failures.append(f"Unknown parent document_id on page {page.get('page_id')}")
            continue
        idx = page.get("page_index")
        pdf_page = page.get("pdf_page")
        if not isinstance(idx, int) or not isinstance(pdf_page, int) or pdf_page != idx + 1 or idx < 0:
            metadata_failures.append(f"Invalid page index mapping on {page.get('page_id')}: idx={idx}, pdf_page={pdf_page}")
        if page.get("status") == "inspected":
            geom = page.get("geometry") or {}
            w = geom.get("width_pt")
            h = geom.get("height_pt")
            if not isinstance(w, (int, float)) or not isinstance(h, (int, float)) or w <= 0 or h <= 0:
                metadata_failures.append(f"Invalid dimensions on {page.get('page_id')}: w={w}, h={h}")

    checks.append(
        {
            "check": "metadata_validity",
            "status": "PASS" if not metadata_failures else "FAIL",
            "expected": "Positive dimensions on inspected pages, pdf_page == page_index + 1, valid parent document",
            "observed": {
                "checked_pages": len(pages),
                "invalid_records": len(metadata_failures),
            },
            "failures": metadata_failures[:25],
        }
    )

    # 4. Routing coverage & uncertainty explanation
    routing_failures: list[str] = []
    for page in pages:
        routes = page.get("routes") or []
        if not routes:
            routing_failures.append(f"No routes assigned on {page.get('page_id')}")
        if page.get("status") == "inspected" and "layout" not in routes:
            routing_failures.append(f"Baseline 'layout' route missing on {page.get('page_id')}")
        if "review" in routes:
            if not (page.get("reason_codes") or []) or not (page.get("pending_checks") or []):
                routing_failures.append(f"Review-routed page missing reason_codes or pending_checks: {page.get('page_id')}")

    checks.append(
        {
            "check": "routing_coverage",
            "status": "PASS" if not routing_failures else "FAIL",
            "expected": "At least one route per page, 'layout' on inspected pages, reason & follow-up on review pages",
            "observed": {
                "checked_pages": len(pages),
                "routing_violations": len(routing_failures),
            },
            "failures": routing_failures[:25],
        }
    )

    # 5. Error visibility
    error_failures: list[str] = []
    for doc in documents:
        if doc.get("status") == "failed" and not doc.get("error"):
            error_failures.append(f"Failed document without error message: {doc.get('relative_path')}")
    for page in pages:
        if page.get("status") == "failed" and not page.get("error"):
            error_failures.append(f"Failed page without error message: {page.get('page_id')}")

    checks.append(
        {
            "check": "error_handling",
            "status": "PASS" if not error_failures else "FAIL",
            "expected": "All document/page failures expose explicit readable errors",
            "observed": {
                "failed_documents": len(failed_docs),
                "failed_pages": sum(1 for p in pages if p.get("status") != "inspected"),
                "silent_failures": len(error_failures),
            },
            "failures": error_failures[:25],
        }
    )

    # 6. Source integrity & practice exclusion
    integrity_errors: list[str] = []
    for doc in documents:
        if doc.get("source_integrity_ok") is not True or doc.get("sha256") != doc.get("sha256_after"):
            integrity_errors.append(f"Hash mismatch for {doc.get('relative_path')}")
        lowered = str(doc.get("relative_path") or "").lower()
        if "practice_questions" in lowered or "practice_answers" in lowered:
            integrity_errors.append(f"Practice file entered inventory: {doc.get('relative_path')}")

    checks.append(
        {
            "check": "source_integrity",
            "status": "PASS" if not integrity_errors else "FAIL",
            "expected": "Pre/post SHA-256 hashes match for all source PDFs and no practice files enter inventories",
            "observed": {
                "verified_documents": len(documents),
                "integrity_violations": len(integrity_errors),
            },
            "failures": integrity_errors,
        }
    )

    return checks


def _normalize_doc_for_comparison(doc: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "document_id": doc.get("document_id"),
        "relative_path": doc.get("relative_path"),
        "size_bytes": doc.get("size_bytes"),
        "sha256": doc.get("sha256"),
        "page_count": doc.get("page_count"),
        "status": doc.get("status"),
    }


def _normalize_page_for_comparison(page: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "page_id": page.get("page_id"),
        "document_id": page.get("document_id"),
        "page_index": page.get("page_index"),
        "pdf_page": page.get("pdf_page"),
        "printed_page": page.get("printed_page"),
        "stripped_char_count": page.get("stripped_char_count"),
        "low_text_flag": page.get("low_text_flag"),
        "text_source": page.get("text_source"),
        "content_candidates": page.get("content_candidates"),
        "candidate_identifiers": page.get("candidate_identifiers"),
        "routes": page.get("routes"),
        "reason_codes": page.get("reason_codes"),
        "status": page.get("status"),
    }


def compare_runs_reproducibility(
    run_a: Mapping[str, Any],
    run_b: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare two inspection runs ignoring run_id, timestamps, and elapsed timing."""
    docs_a = [_normalize_doc_for_comparison(d) for d in run_a.get("documents") or []]
    docs_b = [_normalize_doc_for_comparison(d) for d in run_b.get("documents") or []]
    pages_a = [_normalize_page_for_comparison(p) for p in run_a.get("pages") or []]
    pages_b = [_normalize_page_for_comparison(p) for p in run_b.get("pages") or []]

    failures: list[str] = []
    if docs_a != docs_b:
        failures.append(f"Document inventories differ (count {len(docs_a)} vs {len(docs_b)}).")
    if pages_a != pages_b:
        if len(pages_a) != len(pages_b):
            failures.append(f"Page counts differ ({len(pages_a)} vs {len(pages_b)}).")
        else:
            diffs = [
                pa["page_id"]
                for pa, pb in zip(pages_a, pages_b)
                if pa != pb
            ]
            failures.append(f"Page records differ on {len(diffs)} pages: {diffs[:10]}")

    return {
        "check": "reproducibility",
        "status": "PASS" if not failures else "FAIL",
        "expected": "Identical document IDs, page counts, content candidates, and routes across two runs",
        "observed": {
            "run_a_id": run_a.get("run_id"),
            "run_b_id": run_b.get("run_id"),
            "run_a_pages": len(pages_a),
            "run_b_pages": len(pages_b),
            "identical_stable_fields": not failures,
        },
        "failures": failures,
    }


def evaluate_corpus(
    run_id: str,
    documents: Sequence[Mapping[str, Any]],
    pages: Sequence[Mapping[str, Any]],
    config: InspectionConfig | None = None,
    second_run: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the Phase 1 evaluation report including pending Phase 2 checks."""
    cfg = config or InspectionConfig()
    checks = validate_inventory(documents, pages, config=cfg)

    if second_run is not None:
        current_run = {"run_id": run_id, "documents": documents, "pages": pages}
        checks.append(compare_runs_reproducibility(current_run, second_run))
    else:
        checks.append(
            {
                "check": "reproducibility",
                "status": "PENDING",
                "expected": "Two runs with identical inputs produce identical IDs, counts, and routes",
                "observed": {"note": "Single run only; run evaluation with --recheck to compare two runs."},
                "failures": [],
            }
        )

    # OCR and Docling Heron ONNX layout verification explicitly belong to Phase 2.
    checks.append(
        {
            "check": "phase2_ocr_and_layout_verification",
            "status": "PENDING",
            "expected": "Verify OCR readability and Docling Heron ONNX layout regions in Phase 2",
            "observed": {
                "ocr_routed_pages": sum(1 for p in pages if "ocr" in (p.get("routes") or [])),
                "layout_routed_pages": sum(1 for p in pages if "layout" in (p.get("routes") or [])),
            },
            "failures": [],
        }
    )

    failed_count = sum(1 for c in checks if c["status"] == "FAIL")
    pending_count = sum(1 for c in checks if c["status"] == "PENDING")
    pass_count = sum(1 for c in checks if c["status"] == "PASS")

    overall_status = "FAIL" if failed_count > 0 else ("PASS" if pending_count == 0 else "PASS_WITH_PENDING")

    return {
        "run_id": run_id,
        "generated_at_utc": _utc_now_iso(),
        "overall_status": overall_status,
        "counts": {
            "pass": pass_count,
            "fail": failed_count,
            "pending": pending_count,
        },
        "checks": checks,
    }


def _load_saved_artifacts(output_dir: Path) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    doc_path = output_dir / "document_inventory.json"
    page_path = output_dir / "page_inventory.jsonl"
    doc_payload = json.loads(doc_path.read_text(encoding="utf-8"))
    pages = [
        json.loads(line)
        for line in page_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return str(doc_payload.get("run_id") or uuid.uuid4().hex), list(doc_payload["documents"]), pages


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to evaluate saved artifacts and optionally verify reproducibility."""
    parser = argparse.ArgumentParser(description="Evaluate Phase 1 inspection artifacts.")
    parser.add_argument("--input-dir", type=Path, default=Path("Data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/inspection"))
    parser.add_argument(
        "--recheck",
        action="store_true",
        help="Run a fresh inspection pass to verify reproducibility against saved artifacts.",
    )
    args = parser.parse_args(argv)

    run_id, documents, pages = _load_saved_artifacts(args.output_dir)
    config = InspectionConfig(input_dir=args.input_dir, output_dir=args.output_dir)

    second_run = None
    if args.recheck:
        from src.inspection.pdf_inspector import inspect_corpus

        second_run = inspect_corpus(config=config, write_output=False, run_evaluation=False)

    report = evaluate_corpus(
        run_id=run_id,
        documents=documents,
        pages=pages,
        config=config,
        second_run=second_run,
    )
    eval_path = args.output_dir / "evaluation.json"
    _atomic_write_text(eval_path, _format_json(report))
    print(json.dumps(report["counts"], indent=2))
    return 1 if report["counts"]["fail"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
