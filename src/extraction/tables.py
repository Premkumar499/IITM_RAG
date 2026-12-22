"""Stage 2.4: Digital and scanned table reconstruction and continued-table linking."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.extraction.config import BBOX_SPACE, ExtractionConfig
from src.extraction.contracts import (
    MissingDependencyError,
    make_error_record,
    make_evidence_id,
    validate_evidence_record,
)
from src.extraction.geometry import Box, compute_crop_box_px, validate_page_box
from src.extraction.layout import RenderedPage
from src.extraction.text import OcrAdapter

_UNIT_RE = re.compile(
    r"\((₹\s*in\s*crore|rs\.?\s*in\s*crore|in\s*crore|usd\s*million|million\s*tonnes|per\s*cent|%|mm)\)",
    re.IGNORECASE,
)
_NUMERIC_PARSE_RE = re.compile(r"^[+\-]?(?:₹|rs\.?|usd|\$|€)?\s*([\d,]+(?:\.\d+)?)\s*(%?)$", re.IGNORECASE)


class PdfPlumberTableAdapter:
    """Lazy wrapper around pdfplumber for digital table extraction."""

    model_name = "pdfplumber"

    def extract_tables(
        self,
        pdf_path: Path,
        page_index: int,
        clip_box: Box | None = None,
    ) -> list[dict[str, Any]]:
        try:
            import pdfplumber
        except ImportError as exc:
            raise MissingDependencyError(
                "pdfplumber is not installed; cannot run digital table reconstruction."
            ) from exc

        extracted: list[dict[str, Any]] = []
        with pdfplumber.open(str(pdf_path)) as pdf:
            page = pdf.pages[page_index]
            target = page.crop(clip_box) if clip_box is not None else page
            tables = target.find_tables()
            for tbl in tables:
                rows_text = tbl.extract() or []
                cell_boxes = [list(c) if c is not None else None for c in getattr(tbl, "cells", [])]
                extracted.append(
                    {
                        "bbox": list(tbl.bbox),
                        "rows": rows_text,
                        "cell_boxes": cell_boxes,
                    }
                )
        return extracted


def _parse_numeric_string(raw_text: str | None) -> tuple[float | None, str | None]:
    """Parse numeric value while retaining raw string; never fabricate missing values."""
    if raw_text is None:
        return None, None
    cleaned = raw_text.strip()
    if not cleaned:
        return None, None
    match = _NUMERIC_PARSE_RE.match(cleaned)
    if not match:
        return None, None
    num_str, pct = match.group(1).replace(",", ""), match.group(2)
    try:
        val = float(num_str)
    except ValueError:
        return None, None
    inferred_unit = "%" if pct == "%" else None
    return val, inferred_unit


def _detect_header_depth(rows: Sequence[Sequence[str | None]]) -> int:
    """Estimate number of header rows conservatively without consuming data rows."""
    if not rows:
        return 0
    if len(rows) <= 2:
        return 1
    header_rows = 1
    for row in rows[1:3]:
        non_empty = [str(c).strip() for c in row if c is not None and str(c).strip()]
        if not non_empty or len(non_empty) < len(row):
            break
        numeric_count = sum(1 for c in non_empty if _parse_numeric_string(c)[0] is not None)
        # Column index rows like "(1) (2) (3)" or repeated text subheaders belong to header block.
        is_col_num_row = all(re.fullmatch(r"\(?\d+\)?", c) for c in non_empty)
        prev_row = rows[header_rows - 1]
        prev_has_merged_span = len({str(c).strip() for c in prev_row if c is not None}) < len(prev_row)
        if is_col_num_row or (numeric_count == 0 and prev_has_merged_span):
            header_rows += 1
        else:
            break
    return min(header_rows, len(rows) - 1)


def _merge_multilevel_headers(rows: Sequence[Sequence[str | None]], header_depth: int) -> list[str]:
    """Join multi-level header cells cleanly across merged spans."""
    if not rows or header_depth <= 0:
        return []
    col_count = max(len(r) for r in rows[:header_depth])
    headers: list[str] = []
    for col_idx in range(col_count):
        parts: list[str] = []
        last_seen = ""
        for row_idx in range(header_depth):
            row = rows[row_idx]
            raw_cell = row[col_idx] if col_idx < len(row) else None
            val = " ".join(str(raw_cell).split()) if raw_cell is not None else ""
            if not val and last_seen:
                # Forward-fill merged horizontal header spans inside the same row only if empty.
                pass
            if val and (not parts or parts[-1] != val):
                parts.append(val)
                last_seen = val
        headers.append(" | ".join(parts) if parts else f"col_{col_idx + 1}")
    return headers


def _extract_unit_from_text(text: str | None) -> str | None:
    if not text:
        return None
    match = _UNIT_RE.search(text)
    return match.group(1).strip() if match else None


def _build_cell_records(
    *,
    rows: Sequence[Sequence[str | None]],
    table_bbox: Box | None,
    page_meta: Mapping[str, Any],
    region_id: str,
    method: str,
    title: str | None,
    unit: str | None,
    reporting_period: str | None,
    crop_path: str | None,
    cell_boxes: Sequence[Sequence[float] | None] | None = None,
) -> list[dict[str, Any]]:
    document_id = str(page_meta["document_id"])
    filename = str(page_meta["filename"])
    pdf_page = int(page_meta["pdf_page"])
    printed_page = page_meta.get("printed_page")
    width_pt = page_meta.get("width_pt")
    height_pt = page_meta.get("height_pt")

    header_depth = _detect_header_depth(rows)
    col_headers = _merge_multilevel_headers(rows, header_depth)
    records: list[dict[str, Any]] = []

    cell_seq = 0
    for r_idx, row in enumerate(rows[header_depth:], start=header_depth):
        row_label = " ".join(str(row[0]).split()) if row and row[0] is not None else None
        for c_idx, raw_cell in enumerate(row):
            cell_seq += 1
            col_header = col_headers[c_idx] if c_idx < len(col_headers) else None
            raw_text = " ".join(str(raw_cell).split()) if raw_cell is not None else None
            if raw_text == "":
                raw_text = None

            cell_box: list[float] | None = None
            precision = "table" if table_bbox is not None else "page"
            if cell_boxes is not None:
                flat_idx = r_idx * len(col_headers) + c_idx
                if flat_idx < len(cell_boxes) and cell_boxes[flat_idx] is not None:
                    cell_box = [float(v) for v in cell_boxes[flat_idx]]  # type: ignore[index]
                    precision = "cell"
            if cell_box is None and table_bbox is not None:
                cell_box = list(table_bbox)

            if raw_text is None:
                rec = validate_evidence_record(
                    {
                        "evidence_id": make_evidence_id(
                            document_id, pdf_page, region_id, f"cell{cell_seq:02d}"
                        ),
                        "document_id": document_id,
                        "filename": filename,
                        "pdf_page": pdf_page,
                        "printed_page": printed_page,
                        "region_id": region_id,
                        "type": "table_cell",
                        "raw_text": None,
                        "row_header": row_label,
                        "column_header": col_header,
                        "value": None,
                        "unit": _extract_unit_from_text(col_header) or unit,
                        "qualifier": None,
                        "table_title": title,
                        "reporting_period": reporting_period,
                        "bbox": cell_box,
                        "bbox_space": BBOX_SPACE,
                        "location_precision": precision,
                        "crop_path": crop_path,
                        "method": method,
                        "verification_status": "needs_review",
                        "reason": "unreadable_cell" if method != "native_table" else "empty_cell",
                    },
                    page_width=float(width_pt) if width_pt is not None else None,
                    page_height=float(height_pt) if height_pt is not None else None,
                )
                records.append(rec)
                continue

            parsed_val, inferred_unit = _parse_numeric_string(raw_text)
            cell_unit = inferred_unit or _extract_unit_from_text(col_header) or unit
            rec = validate_evidence_record(
                {
                    "evidence_id": make_evidence_id(
                        document_id, pdf_page, region_id, f"cell{cell_seq:02d}"
                    ),
                    "document_id": document_id,
                    "filename": filename,
                    "pdf_page": pdf_page,
                    "printed_page": printed_page,
                    "region_id": region_id,
                    "type": "table_cell",
                    "raw_text": raw_text,
                    "row_header": row_label,
                    "column_header": col_header,
                    "value": parsed_val,
                    "unit": cell_unit,
                    "qualifier": None,
                    "table_title": title,
                    "reporting_period": reporting_period,
                    "bbox": cell_box,
                    "bbox_space": BBOX_SPACE,
                    "location_precision": precision,
                    "crop_path": crop_path,
                    "method": method,
                    "verification_status": "extracted",
                },
                page_width=float(width_pt) if width_pt is not None else None,
                page_height=float(height_pt) if height_pt is not None else None,
            )
            records.append(rec)

    return records


def reconstruct_table(
    pdf_path: Path,
    page_index: int,
    table_region: Mapping[str, Any],
    page_meta: Mapping[str, Any],
    *,
    rendered: RenderedPage | None = None,
    ocr_adapter: OcrAdapter | None = None,
    native_adapter: PdfPlumberTableAdapter | None = None,
    crop_dir: Path | None = None,
    config: ExtractionConfig | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stage 2.4: Reconstruct digital or scanned tables preserving headers, units, and cell boxes."""
    cfg = config or ExtractionConfig()
    document_id = str(page_meta["document_id"])
    pdf_page = int(page_meta["pdf_page"])
    region_id = str(table_region.get("region_id") or "table01")
    is_scan = page_meta.get("text_source") in {"image_only", "degraded_native_text"}

    rbox_raw = table_region.get("bbox")
    table_box: Box | None = (
        (float(rbox_raw[0]), float(rbox_raw[1]), float(rbox_raw[2]), float(rbox_raw[3]))
        if rbox_raw and len(rbox_raw) == 4
        else None
    )
    title = table_region.get("caption") or (
        (page_meta.get("table_captions") or [None])[0]
    )
    unit = _extract_unit_from_text(title)
    reporting_period = table_region.get("reporting_period")
    errors: list[dict[str, Any]] = []

    if not is_scan:
        adapter = native_adapter or PdfPlumberTableAdapter()
        tables = adapter.extract_tables(pdf_path, page_index, clip_box=table_box)
        all_records: list[dict[str, Any]] = []
        for idx, tbl in enumerate(tables):
            tbl_bbox_raw = tbl.get("bbox") or rbox_raw
            tbl_box: Box | None = (
                (float(tbl_bbox_raw[0]), float(tbl_bbox_raw[1]), float(tbl_bbox_raw[2]), float(tbl_bbox_raw[3]))
                if tbl_bbox_raw and len(tbl_bbox_raw) == 4
                else None
            )
            if tbl_box is not None and page_meta.get("width_pt") and page_meta.get("height_pt"):
                try:
                    validate_page_box(
                        tbl_box, float(page_meta["width_pt"]), float(page_meta["height_pt"])
                    )
                except ValueError as exc:
                    errors.append(
                        make_error_record(
                            run_id=str(page_meta.get("run_id") or ""),
                            document_id=document_id,
                            pdf_page=pdf_page,
                            region_id=region_id,
                            stage="table_geometry",
                            error_type="ValueError",
                            message=str(exc),
                            context={"raw_table_box": list(tbl_box)},
                        )
                    )
                    tbl_box = None
            sub_region_id = region_id if idx == 0 else f"{region_id}_t{idx + 1}"
            all_records.extend(
                _build_cell_records(
                    rows=tbl.get("rows") or [],
                    table_bbox=tbl_box,
                    page_meta=page_meta,
                    region_id=sub_region_id,
                    method="native_table",
                    title=title,
                    unit=unit,
                    reporting_period=reporting_period,
                    crop_path=None,
                    cell_boxes=tbl.get("cell_boxes"),
                )
            )
        return all_records, errors

    # Scanned table path: combine structure/crop with OCR cell recognition.
    if rendered is None or ocr_adapter is None:
        return [
            validate_evidence_record(
                {
                    "evidence_id": make_evidence_id(document_id, pdf_page, region_id, "tbl_unres"),
                    "document_id": document_id,
                    "filename": str(page_meta["filename"]),
                    "pdf_page": pdf_page,
                    "printed_page": page_meta.get("printed_page"),
                    "region_id": region_id,
                    "type": "table_cell",
                    "raw_text": None,
                    "row_header": None,
                    "column_header": None,
                    "value": None,
                    "unit": unit,
                    "qualifier": None,
                    "bbox": list(table_box) if table_box else None,
                    "bbox_space": BBOX_SPACE,
                    "location_precision": "table" if table_box else "page",
                    "crop_path": None,
                    "method": "ocr",
                    "verification_status": "needs_review",
                    "reason": "missing_rendered_page_or_ocr_adapter",
                }
            )
        ], errors

    crop_rel: str | None = None
    crop_img = rendered.image
    if table_box is not None:
        crop_px = compute_crop_box_px(
            table_box, rendered.transform, padding_pt=cfg.crop_padding_pt
        )
        crop_img = rendered.image.crop(crop_px)
        if crop_dir is not None:
            crop_dir.mkdir(parents=True, exist_ok=True)
            crop_img.save(crop_dir / f"{region_id}.png")
            crop_rel = f"pages/{document_id}/{pdf_page:04d}/{region_id}.png"

    ocr_out = ocr_adapter.recognize(crop_img, {**page_meta, "region_id": region_id, "expected_type": "table"})
    rows = ocr_out.get("table_rows")
    if not rows:
        return [
            validate_evidence_record(
                {
                    "evidence_id": make_evidence_id(document_id, pdf_page, region_id, "tbl_unres"),
                    "document_id": document_id,
                    "filename": str(page_meta["filename"]),
                    "pdf_page": pdf_page,
                    "printed_page": page_meta.get("printed_page"),
                    "region_id": region_id,
                    "type": "table_cell",
                    "raw_text": ocr_out.get("full_text") or None,
                    "row_header": None,
                    "column_header": None,
                    "value": None,
                    "unit": unit,
                    "qualifier": None,
                    "bbox": list(table_box) if table_box else None,
                    "bbox_space": BBOX_SPACE,
                    "location_precision": "table" if table_box else "page",
                    "crop_path": crop_rel,
                    "method": getattr(ocr_adapter, "model_name", cfg.ocr_backend),
                    "verification_status": "needs_review",
                    "reason": "table_structure_unresolved",
                }
            )
        ], errors

    return (
        _build_cell_records(
            rows=rows,
            table_bbox=table_box,
            page_meta=page_meta,
            region_id=region_id,
            method=getattr(ocr_adapter, "model_name", cfg.ocr_backend),
            title=title,
            unit=unit,
            reporting_period=reporting_period,
            crop_path=crop_rel,
        ),
        errors,
    )


def link_continued_tables(table_summaries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Link multi-page tables only when title, normalized headers, and units all match."""
    ordered = sorted(
        table_summaries,
        key=lambda t: (str(t["document_id"]), int(t["pdf_page"]), str(t["region_id"])),
    )
    linked: list[dict[str, Any]] = []
    group_counter = 0

    for entry in ordered:
        current = dict(entry)
        norm_headers = tuple(str(h).strip().lower() for h in (current.get("headers") or []))
        norm_title = re.sub(r"\s*\(\s*(?:contd\.?|continued)\s*\)\s*", "", str(current.get("title") or "").lower()).strip()
        norm_unit = str(current.get("unit") or "").strip().lower()

        if linked:
            prev = linked[-1]
            prev_headers = tuple(str(h).strip().lower() for h in (prev.get("headers") or []))
            prev_title = re.sub(r"\s*\(\s*(?:contd\.?|continued)\s*\)\s*", "", str(prev.get("title") or "").lower()).strip()
            prev_unit = str(prev.get("unit") or "").strip().lower()
            same_doc = prev["document_id"] == current["document_id"]
            consecutive_page = int(current["pdf_page"]) == int(prev["pdf_page"]) + 1
            if (
                same_doc
                and consecutive_page
                and norm_headers
                and norm_headers == prev_headers
                and norm_title == prev_title
                and norm_unit == prev_unit
            ):
                current["continued_table_group_id"] = prev["continued_table_group_id"]
                current["continuation_of_page"] = prev["pdf_page"]
                linked.append(current)
                continue

        group_counter += 1
        current["continued_table_group_id"] = f"{current['document_id']}-tblgrp{group_counter:03d}"
        current["continuation_of_page"] = None
        linked.append(current)

    return linked
