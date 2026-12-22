"""Integration and unit tests for PDF discovery, inspection, mapping, errors, and artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from src.inspection.config import InspectionConfig
from src.inspection.pdf_inspector import (
    discover_pdfs,
    extract_structure_signals,
    inspect_corpus,
    inspect_document,
    main as inspector_main,
    write_artifacts,
)
from tests.conftest import (
    build_mixed_chart_pdf,
    build_scanned_image_pdf,
    build_text_pdf,
)


def test_discover_pdfs_deterministic_order_and_exclusions(tmp_path: Path) -> None:
    build_text_pdf(tmp_path / "b_report.PDF", [["Hello world report page content " * 5]])
    build_text_pdf(tmp_path / "sub" / "a_report.pdf", [["Subfolder report page content " * 5]])
    build_text_pdf(tmp_path / "practice_questions.pdf", [["Should be excluded"]])
    build_text_pdf(tmp_path / "practice_answers_v2.pdf", [["Should be excluded"]])
    build_text_pdf(tmp_path / "artifacts" / "generated.pdf", [["Should be excluded"]])
    (tmp_path / "notes.txt").write_text("not a pdf", encoding="utf-8")

    found = discover_pdfs(tmp_path)
    rels = [p.relative_to(tmp_path).as_posix() for p in found]
    assert rels == ["b_report.PDF", "sub/a_report.pdf"]


def test_page_number_mapping_and_printed_label(tmp_path: Path) -> None:
    pdf_path = build_text_pdf(
        tmp_path / "report.pdf",
        [
            ["Report Header", "126", "First physical page body text with enough characters to pass threshold."],
            ["Report Header", "127", "Second physical page body text with enough characters to pass threshold."],
        ],
    )
    doc_rec, pages = inspect_document(pdf_path, input_dir=tmp_path)
    assert doc_rec["status"] == "inspected"
    assert doc_rec["page_count"] == 2
    assert [p["page_index"] for p in pages] == [0, 1]
    assert [p["pdf_page"] for p in pages] == [1, 2]
    assert [p["printed_page"] for p in pages] == ["126", "127"]


def test_mixed_chart_and_scanned_pdf_inspection(tmp_path: Path) -> None:
    build_mixed_chart_pdf(tmp_path / "mixed_chart.pdf")
    build_scanned_image_pdf(tmp_path / "scanned_page.pdf")

    cfg = InspectionConfig(
        input_dir=tmp_path,
        output_dir=tmp_path / "out",
        expected_reference_pdfs=None,
        expected_reference_pages=None,
    )
    res = inspect_corpus(cfg, write_output=True, run_evaluation=True)
    pages_by_name = {p["filename"]: p for p in res["pages"]}

    mixed = pages_by_name["mixed_chart.pdf"]
    assert mixed["candidate_identifiers"] == ["IV.12", "IV.13"]
    assert set(mixed["routes"]) == {"native_text", "layout", "visual"}

    scan = pages_by_name["scanned_page.pdf"]
    assert scan["text_source"] == "image_only"
    assert scan["low_text_flag"] is True
    assert set(scan["routes"]) == {"layout", "ocr"}


def test_misleading_prose_caption_extraction() -> None:
    prose = (
        "4.17. The price pressures remained high (Chart IV.6a). "
        "As shown in Table 2.1 earlier, inflation moderated.\n"
        "4.33 Since 2005, India exported USD 462.7 million in FY23 vs 91.8 million and grew 168 per cent over 17 years.\n"
        "4.34 Between 2007, 2019, and 2021, 310 export items and 115 sub-sectors were covered across 11 broad sectors.\n"
        "4.35 Another 95 sub-sectors and 60 partners were reported in 2022, 2023, and 2024 with 12 agreements."
    )
    signals = extract_structure_signals(prose, InspectionConfig())
    assert signals["has_chart_caption_match"] is False
    assert signals["has_table_caption_match"] is False
    assert signals["candidate_identifiers"] == []
    assert signals["aligned_numeric_row_count"] == 0
    assert signals["has_prose_chart_ref"] is True
    assert signals["has_prose_table_ref"] is True


def test_duplicate_pdfs_and_malformed_file_handling(tmp_path: Path) -> None:
    p1 = build_text_pdf(tmp_path / "orig.pdf", [["Same content repeated across files for duplicate test." * 2]])
    (tmp_path / "copy.pdf").write_bytes(p1.read_bytes())
    (tmp_path / "corrupt.pdf").write_bytes(b"%PDF-1.4\nnot-actually-a-valid-pdf")

    cfg = InspectionConfig(
        input_dir=tmp_path,
        output_dir=tmp_path / "out",
        expected_reference_pdfs=None,
        expected_reference_pages=None,
    )
    res = inspect_corpus(cfg, write_output=True, run_evaluation=True)

    assert len(res["duplicate_groups"]) == 1
    assert res["duplicate_groups"][0]["count"] == 2
    docs_by_name = {d["filename"]: d for d in res["documents"]}
    assert docs_by_name["orig.pdf"]["is_duplicate_content"] is True
    assert docs_by_name["copy.pdf"]["is_duplicate_content"] is True
    assert docs_by_name["corrupt.pdf"]["status"] == "failed"
    assert docs_by_name["corrupt.pdf"]["page_count"] is None
    assert docs_by_name["corrupt.pdf"]["error"]

    # Evaluation must flag dataset_coverage failure when a corrupt PDF exists.
    checks = {c["check"]: c for c in res["evaluation"]["checks"]}
    assert checks["dataset_coverage"]["status"] == "FAIL"
    assert checks["error_handling"]["status"] == "PASS"


def test_artifact_output_consistency_and_reproducibility(tmp_path: Path) -> None:
    build_text_pdf(
        tmp_path / "sample.pdf",
        [
            [
                "Table 1.1: Revenue summary",
                "Year   Tax   Non-Tax   Total",
                "2022   100   25        125",
                "2023   120   30        150",
                "2024   140   35        175",
            ],
            ["This page has been left blank"],
        ],
    )
    out_dir = tmp_path / "artifacts"
    cfg = InspectionConfig(
        input_dir=tmp_path,
        output_dir=out_dir,
        expected_reference_pdfs=None,
        expected_reference_pages=None,
    )

    run1 = inspect_corpus(cfg, write_output=True, run_evaluation=True)
    run2 = inspect_corpus(cfg, write_output=True, run_evaluation=True)

    assert (out_dir / "document_inventory.json").exists()
    assert (out_dir / "page_inventory.jsonl").exists()
    assert (out_dir / "inspection_summary.json").exists()
    assert (out_dir / "review_queue.jsonl").exists()
    assert (out_dir / "evaluation.json").exists()

    # Rerun must replace, not append duplicates.
    page_lines = [
        json.loads(line)
        for line in (out_dir / "page_inventory.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(page_lines) == 2
    assert all(rec["run_id"] == run2["run_id"] for rec in page_lines)
    assert run1["pages"][0]["routes"] == run2["pages"][0]["routes"]
    assert run1["pages"][1]["routes"] == run2["pages"][1]["routes"]


def test_missing_or_empty_input_dir_returns_nonzero_exit(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    out_dir = tmp_path / "out"

    assert inspector_main(["--input-dir", str(missing_dir), "--output-dir", str(out_dir)]) != 0
    assert inspector_main(["--input-dir", str(empty_dir), "--output-dir", str(out_dir)]) != 0


def test_summary_is_written_last_as_completion_marker(tmp_path: Path, monkeypatch: object) -> None:
    build_text_pdf(tmp_path / "a.pdf", [["Page one text content long enough for usable native text."]])
    cfg = InspectionConfig(
        input_dir=tmp_path,
        output_dir=tmp_path / "out",
        expected_reference_pdfs=None,
        expected_reference_pages=None,
    )
    results = inspect_corpus(cfg, write_output=False, run_evaluation=True)
    write_order: list[str] = []

    import src.inspection.pdf_inspector as mod

    orig_write = mod._atomic_write_text

    def tracking_write(target: Path, content: str) -> None:
        write_order.append(target.name)
        orig_write(target, content)

    monkeypatch.setattr(mod, "_atomic_write_text", tracking_write)  # type: ignore[attr-defined]
    write_artifacts(results, cfg.output_dir)
    assert write_order[-1] == "inspection_summary.json"
