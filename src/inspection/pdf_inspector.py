"""Phase 1 dataset inspection CLI and PDFium profiling pipeline."""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import logging
import os
import re
import tempfile
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

from src.inspection.config import COORDINATE_CONVENTION, InspectionConfig
from src.inspection.routing import choose_routes, classify_content

LOGGER = logging.getLogger("inspection.pdf_inspector")

_LINE_CHART_CAPTION_RE = re.compile(
    r"^\s*(?:chart|figure|fig\.?|graph|map)\s+([IVXLC\d]+[\dA-Za-z.\-]*)\b(?:\s*[:.\-\u2013\u2014]|\s+[A-Z(])?",
    re.IGNORECASE,
)
_LINE_TABLE_CAPTION_RE = re.compile(
    r"^\s*(?:table)\s+([IVXLC\d]+[\dA-Za-z.\-]*)\b(?:\s*[:.\-\u2013\u2014]|\s+[A-Z(])?",
    re.IGNORECASE,
)
_PROSE_CHART_REF_RE = re.compile(
    r"\b(?:chart|figure|fig\.?|graph|map)\s+([IVXLC\d]+[\dA-Za-z.\-]*)\b",
    re.IGNORECASE,
)
_PROSE_TABLE_REF_RE = re.compile(
    r"\b(?:table)\s+([IVXLC\d]+[\dA-Za-z.\-]*)\b",
    re.IGNORECASE,
)
_NUMERIC_TOKEN_RE = re.compile(r"^(?:₹|\$|€)?[+\-]?\d[\d,]*(?:\.\d+)?%?$")
_MULTI_SPACE_GAP_RE = re.compile(r"\S\s{2,}\S")
_CID_GLYPH_RE = re.compile(r"\(cid:\d+\)")
_STANDALONE_PAGE_NUM_RE = re.compile(r"^(?:[1-9]\d{0,3}|[ivxlcdm]{1,6}|[A-Z]-\d{1,3})$")
_TRAILING_DOTS_PAGE_RE = re.compile(r"^([A-Z]-\d{1,3})\.{2,}$")
_BLANK_NOTICE_PATTERNS: tuple[str, ...] = (
    "this page has been left blank",
    "this page is intentionally left blank",
    "intentionally left blank",
    "page left blank",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_excluded_path(rel_path: Path, config: InspectionConfig) -> bool:
    for part in rel_path.parts[:-1]:
        if part.startswith(".") or part in config.excluded_dirs:
            return True
    filename = rel_path.name
    if filename.startswith("."):
        return True
    lowered = filename.lower()
    for pattern in config.excluded_name_patterns:
        if fnmatch.fnmatch(lowered, pattern.lower()):
            return True
    return False


def discover_pdfs(
    input_dir: Path,
    config: InspectionConfig | None = None,
) -> list[Path]:
    """Recursively discover PDFs in deterministic POSIX relative-path order."""
    cfg = config or InspectionConfig()
    root = Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"Input directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {root}")

    discovered: list[tuple[str, Path]] = []
    for candidate in root.rglob("*"):
        if not candidate.is_file():
            continue
        if candidate.suffix.lower() != ".pdf":
            continue
        rel_path = candidate.relative_to(root)
        if _is_excluded_path(rel_path, cfg):
            continue
        discovered.append((rel_path.as_posix(), candidate))

    discovered.sort(key=lambda item: item[0])
    return [item[1] for item in discovered]


def derive_document_id(relative_path: Path | str) -> str:
    """Derive a stable, path-deterministic document ID independent of file content."""
    posix_rel = Path(relative_path).as_posix()
    stem = Path(posix_rel).stem
    slug = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_") or "document"
    slug = slug[:40].rstrip("_")
    path_digest = hashlib.sha256(posix_rel.encode("utf-8")).hexdigest()[:8]
    return f"{slug}__{path_digest}"


def hash_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute streaming SHA-256 hex digest without loading the file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def detect_printed_page_label(
    doc: pdfium.PdfDocument | None,
    page_index: int,
    raw_text: str,
) -> str | None:
    """Conservatively detect a printed page label; return None when uncertain."""
    if doc is not None:
        try:
            pdf_label = doc.get_page_label(page_index)
        except Exception:
            pdf_label = ""
        if isinstance(pdf_label, str) and pdf_label.strip():
            return pdf_label.strip()

    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if len(lines) < 3:
        return None

    candidates: list[str] = []
    # Top 2 lines (skip "02\nCHAPTER" style chapter badges)
    if not (len(lines) >= 2 and lines[1].upper().startswith("CHAPTER")):
        candidates.extend(lines[:2])
    # Bottom line
    candidates.append(lines[-1])

    for line in candidates:
        dots_match = _TRAILING_DOTS_PAGE_RE.match(line)
        if dots_match:
            return dots_match.group(1)
        if _STANDALONE_PAGE_NUM_RE.match(line):
            return line

    return None


def _transform_box_to_top_left(
    bounds: tuple[float, float, float, float],
    mediabox: tuple[float, float, float, float],
    rotation_deg: int,
) -> list[float]:
    """Convert PDFium bottom-left MediaBox bounds to top-left page coordinates in PDF points."""
    left, bottom, right, top = bounds
    mx0, my0, mx1, my1 = mediabox
    mw = mx1 - mx0
    mh = my1 - my0

    u0, u1 = left - mx0, right - mx0
    v0, v1 = bottom - my0, top - my0

    rot = rotation_deg % 360
    if rot == 0:
        xs = (u0, u1)
        ys = (mh - v1, mh - v0)
    elif rot == 90:
        xs = (v0, v1)
        ys = (u0, u1)
    elif rot == 180:
        xs = (mw - u1, mw - u0)
        ys = (v0, v1)
    elif rot == 270:
        xs = (mh - v1, mh - v0)
        ys = (mw - u1, mw - u0)
    else:
        xs = (u0, u1)
        ys = (mh - v1, mh - v0)

    return [
        round(min(xs), 2),
        round(min(ys), 2),
        round(max(xs), 2),
        round(max(ys), 2),
    ]


def assess_text_quality(
    raw_text: str,
    text_object_count: int,
    config: InspectionConfig,
) -> dict[str, Any]:
    """Compute character counts, text quality status, broken-text signals, and preview."""
    raw_char_count = len(raw_text)
    stripped = raw_text.strip()
    stripped_char_count = len(stripped)
    alnum_char_count = sum(1 for ch in stripped if ch.isalnum())

    broken_signals: list[str] = []
    if text_object_count > 0 and stripped_char_count == 0:
        broken_signals.append("whitespace_only_text_objects")

    replacement_count = raw_text.count("\ufffd") + raw_text.count("\ufffe")
    if replacement_count > 0:
        broken_signals.append("replacement_char_present")

    cid_matches = _CID_GLYPH_RE.findall(raw_text)
    if cid_matches:
        broken_signals.append("cid_glyph_pattern")

    control_count = sum(
        1
        for ch in stripped
        if ord(ch) < 32 and ch not in ("\n", "\r", "\t")
    )
    if control_count > 0:
        broken_signals.append("control_chars_present")

    anomaly_count = replacement_count + control_count + len(cid_matches) * 5
    anomaly_ratio = anomaly_count / max(stripped_char_count, 1)

    low_text_flag = stripped_char_count < config.low_text_char_threshold

    if stripped_char_count == 0:
        text_quality = "empty"
    elif anomaly_ratio >= 0.05 or len(cid_matches) >= 3 or (alnum_char_count == 0 and stripped_char_count >= 10):
        text_quality = "degraded"
    elif low_text_flag:
        text_quality = "minimal"
    else:
        text_quality = "usable"

    preview: str | None = None
    if stripped_char_count > 0:
        normalized = " ".join(stripped.split())
        preview = normalized[: config.text_preview_max_chars]

    return {
        "raw_char_count": raw_char_count,
        "stripped_char_count": stripped_char_count,
        "alnum_char_count": alnum_char_count,
        "low_text_flag": low_text_flag,
        "low_text_threshold": config.low_text_char_threshold,
        "broken_text_signals": broken_signals,
        "text_quality": text_quality,
        "text_preview": preview,
    }


def extract_structure_signals(
    raw_text: str,
    config: InspectionConfig,
) -> dict[str, Any]:
    """Extract caption matches, prose references, numeric rows, and blank notices."""
    del config  # Reserved for future pattern configuration
    chart_captions: list[str] = []
    table_captions: list[str] = []
    candidate_identifiers: list[str] = []

    def add_id(identifier: str) -> None:
        cleaned = identifier.rstrip(".:,;)")
        if cleaned and cleaned not in candidate_identifiers:
            candidate_identifiers.append(cleaned)

    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    aligned_numeric_row_count = 0

    for line in lines:
        chart_match = _LINE_CHART_CAPTION_RE.match(line)
        if chart_match:
            chart_captions.append(line[:140])
            add_id(chart_match.group(1))

        table_match = _LINE_TABLE_CAPTION_RE.match(line)
        if table_match:
            table_captions.append(line[:140])
            add_id(table_match.group(1))

        tokens = [tok.strip("(),;") for tok in line.split()]
        numeric_tokens = [tok for tok in tokens if tok and _NUMERIC_TOKEN_RE.match(tok)]
        numeric_ratio = len(numeric_tokens) / max(len(tokens), 1)
        looks_like_prose_sentence = line.endswith(".") and numeric_ratio < 0.65
        if (
            len(numeric_tokens) >= 3
            and not looks_like_prose_sentence
            and (numeric_ratio >= 0.5 or (bool(_MULTI_SPACE_GAP_RE.search(line)) and numeric_ratio >= 0.35))
        ):
            aligned_numeric_row_count += 1

    prose_chart_refs = [m.group(1) for m in _PROSE_CHART_REF_RE.finditer(raw_text)]
    prose_table_refs = [m.group(1) for m in _PROSE_TABLE_REF_RE.finditer(raw_text)]

    lowered = " ".join(raw_text.lower().split())
    explicit_blank_notice = any(pattern in lowered for pattern in _BLANK_NOTICE_PATTERNS)

    return {
        "candidate_identifiers": candidate_identifiers,
        "chart_captions": chart_captions,
        "table_captions": table_captions,
        "has_chart_caption_match": bool(chart_captions),
        "has_table_caption_match": bool(table_captions),
        "has_prose_chart_ref": bool(prose_chart_refs),
        "has_prose_table_ref": bool(prose_table_refs),
        "aligned_numeric_row_count": aligned_numeric_row_count,
        "explicit_blank_notice": explicit_blank_notice,
    }


def collect_page_signals(
    page: pdfium.PdfPage,
    page_index: int,
    doc: pdfium.PdfDocument | None = None,
    config: InspectionConfig | None = None,
) -> dict[str, Any]:
    """Collect raw geometry, text, visual object, and structure signals for one page."""
    cfg = config or InspectionConfig()
    width_pt, height_pt = (float(v) for v in page.get_size())
    rotation_deg = int(page.get_rotation())
    mediabox = tuple(float(v) for v in page.get_mediabox())

    raw_text = ""
    textpage = None
    try:
        textpage = page.get_textpage()
        raw_text = textpage.get_text_range() or ""
    finally:
        if textpage is not None:
            textpage.close()

    text_object_count = 0
    image_object_count = 0
    path_object_count = 0
    shading_object_count = 0
    form_object_count = 0
    image_boxes_top_left: list[list[float]] = []
    image_area_ratios: list[float] = []
    visual_signals_available = True

    page_area = max(width_pt * height_pt, 1.0)
    try:
        for obj in page.get_objects(max_depth=3):
            obj_type = obj.type
            if obj_type == pdfium_c.FPDF_PAGEOBJ_TEXT:
                text_object_count += 1
            elif obj_type == pdfium_c.FPDF_PAGEOBJ_PATH:
                path_object_count += 1
            elif obj_type == pdfium_c.FPDF_PAGEOBJ_SHADING:
                shading_object_count += 1
            elif obj_type == pdfium_c.FPDF_PAGEOBJ_FORM:
                form_object_count += 1
            elif obj_type == pdfium_c.FPDF_PAGEOBJ_IMAGE:
                image_object_count += 1
                try:
                    bounds = obj.get_bounds()
                except Exception:
                    bounds = None
                if bounds is not None and len(bounds) == 4:
                    box = _transform_box_to_top_left(
                        (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3])),
                        mediabox,
                        rotation_deg,
                    )
                    image_boxes_top_left.append(box)
                    clipped_w = max(0.0, min(box[2], width_pt) - max(box[0], 0.0))
                    clipped_h = max(0.0, min(box[3], height_pt) - max(box[1], 0.0))
                    image_area_ratios.append((clipped_w * clipped_h) / page_area)
    except Exception as exc:
        LOGGER.warning("Visual object inspection failed on page_index=%d: %s", page_index, exc)
        visual_signals_available = False

    max_image_area_ratio = round(max(image_area_ratios), 4) if image_area_ratios else 0.0
    total_image_area_ratio = round(min(sum(image_area_ratios), 1.0), 4) if image_area_ratios else 0.0

    text_signals = assess_text_quality(raw_text, text_object_count, cfg)
    structure_signals = extract_structure_signals(raw_text, cfg)
    printed_page = detect_printed_page_label(doc, page_index, raw_text)

    signals: dict[str, Any] = {
        "page_index": page_index,
        "pdf_page": page_index + 1,
        "printed_page": printed_page,
        "geometry": {
            "width_pt": round(width_pt, 2),
            "height_pt": round(height_pt, 2),
            "rotation_deg": rotation_deg,
            "coordinate_convention": COORDINATE_CONVENTION,
            "mediabox_pt": [round(v, 2) for v in mediabox],
            "image_boxes_pt": image_boxes_top_left if image_boxes_top_left else None,
        },
        "visual_signals_available": visual_signals_available,
        "text_object_count": text_object_count,
        "image_object_count": image_object_count,
        "path_object_count": path_object_count,
        "shading_object_count": shading_object_count,
        "form_object_count": form_object_count,
        "max_image_area_ratio": max_image_area_ratio if visual_signals_available else None,
        "total_image_area_ratio": total_image_area_ratio if visual_signals_available else None,
        "status": "inspected",
        "error": None,
    }
    signals.update(text_signals)
    signals.update(structure_signals)
    return signals


def inspect_page(
    page: pdfium.PdfPage,
    page_index: int,
    document_meta: Mapping[str, Any],
    doc: pdfium.PdfDocument | None = None,
    config: InspectionConfig | None = None,
) -> dict[str, Any]:
    """Inspect a single page and attach classification and Phase 2 extraction routes."""
    cfg = config or InspectionConfig()
    document_id = str(document_meta["document_id"])
    filename = str(document_meta["filename"])
    relative_path = str(document_meta["relative_path"])
    pdf_page = page_index + 1
    page_id = f"{document_id}:p{pdf_page:04d}"

    try:
        signals = collect_page_signals(page, page_index, doc=doc, config=cfg)
    except Exception as exc:
        LOGGER.warning("Failed inspecting %s page %d: %s", relative_path, pdf_page, exc)
        signals = {
            "page_index": page_index,
            "pdf_page": pdf_page,
            "printed_page": None,
            "geometry": {
                "width_pt": None,
                "height_pt": None,
                "rotation_deg": None,
                "coordinate_convention": COORDINATE_CONVENTION,
                "mediabox_pt": None,
                "image_boxes_pt": None,
            },
            "visual_signals_available": False,
            "raw_char_count": None,
            "stripped_char_count": None,
            "alnum_char_count": None,
            "low_text_flag": None,
            "low_text_threshold": cfg.low_text_char_threshold,
            "broken_text_signals": [],
            "text_quality": "unknown",
            "text_preview": None,
            "text_object_count": None,
            "image_object_count": None,
            "path_object_count": None,
            "shading_object_count": None,
            "form_object_count": None,
            "max_image_area_ratio": None,
            "total_image_area_ratio": None,
            "candidate_identifiers": [],
            "chart_captions": [],
            "table_captions": [],
            "has_chart_caption_match": False,
            "has_table_caption_match": False,
            "has_prose_chart_ref": False,
            "has_prose_table_ref": False,
            "aligned_numeric_row_count": 0,
            "explicit_blank_notice": False,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }

    classification = classify_content(signals, cfg)
    routing = choose_routes(signals, cfg, classification=classification)

    record: dict[str, Any] = {
        "page_id": page_id,
        "document_id": document_id,
        "filename": filename,
        "relative_path": relative_path,
    }
    record.update(signals)
    record.update(routing)
    return record


def inspect_document(
    pdf_path: Path,
    input_dir: Path | None = None,
    config: InspectionConfig | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Open one PDF independently, inspect all pages sequentially, and verify source hash."""
    cfg = config or InspectionConfig()
    resolved_path = Path(pdf_path)
    base_dir = Path(input_dir) if input_dir is not None else resolved_path.parent
    rel_path = resolved_path.relative_to(base_dir)
    rel_posix = rel_path.as_posix()
    document_id = derive_document_id(rel_path)

    size_bytes = resolved_path.stat().st_size
    sha256_before = hash_file(resolved_path, chunk_size=cfg.hash_chunk_size_bytes)

    doc_record: dict[str, Any] = {
        "document_id": document_id,
        "filename": resolved_path.name,
        "relative_path": rel_posix,
        "size_bytes": size_bytes,
        "sha256": sha256_before,
        "sha256_after": sha256_before,
        "source_integrity_ok": True,
        "page_count": None,
        "inspected_page_count": 0,
        "failed_page_count": 0,
        "status": "failed",
        "error": None,
        "duplicate_group_sha256": None,
        "is_duplicate_content": False,
    }

    pages: list[dict[str, Any]] = []
    doc: pdfium.PdfDocument | None = None
    try:
        doc = pdfium.PdfDocument(resolved_path)
        page_count = len(doc)
        doc_record["page_count"] = page_count

        for page_index in range(page_count):
            page: pdfium.PdfPage | None = None
            try:
                page = doc[page_index]
                page_record = inspect_page(
                    page=page,
                    page_index=page_index,
                    document_meta=doc_record,
                    doc=doc,
                    config=cfg,
                )
            except Exception as exc:
                LOGGER.warning(
                    "Failed loading page %d of %s: %s", page_index + 1, rel_posix, exc
                )
                failed_signals = {
                    "page_index": page_index,
                    "pdf_page": page_index + 1,
                    "printed_page": None,
                    "geometry": {
                        "width_pt": None,
                        "height_pt": None,
                        "rotation_deg": None,
                        "coordinate_convention": COORDINATE_CONVENTION,
                        "mediabox_pt": None,
                        "image_boxes_pt": None,
                    },
                    "visual_signals_available": False,
                    "raw_char_count": None,
                    "stripped_char_count": None,
                    "alnum_char_count": None,
                    "low_text_flag": None,
                    "low_text_threshold": cfg.low_text_char_threshold,
                    "broken_text_signals": [],
                    "text_quality": "unknown",
                    "text_preview": None,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                routing = choose_routes(failed_signals, cfg)
                page_record = {
                    "page_id": f"{document_id}:p{page_index + 1:04d}",
                    "document_id": document_id,
                    "filename": resolved_path.name,
                    "relative_path": rel_posix,
                    **failed_signals,
                    **routing,
                }
            finally:
                if page is not None:
                    page.close()

            pages.append(page_record)

        inspected_count = sum(1 for p in pages if p.get("status") == "inspected")
        failed_count = sum(1 for p in pages if p.get("status") != "inspected")
        doc_record["inspected_page_count"] = inspected_count
        doc_record["failed_page_count"] = failed_count
        doc_record["status"] = "inspected" if failed_count == 0 else "partial"
    except Exception as exc:
        LOGGER.error("Failed opening PDF %s: %s", rel_posix, exc)
        doc_record["status"] = "failed"
        doc_record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if doc is not None:
            doc.close()

    sha256_after = hash_file(resolved_path, chunk_size=cfg.hash_chunk_size_bytes)
    doc_record["sha256_after"] = sha256_after
    doc_record["source_integrity_ok"] = sha256_before == sha256_after
    if not doc_record["source_integrity_ok"]:
        doc_record["status"] = "failed"
        doc_record["error"] = "SourceIntegrityError: Source file hash changed during inspection."

    return doc_record, pages


def _build_duplicate_groups(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for doc in documents:
        by_hash[str(doc["sha256"])].append(doc)

    groups: list[dict[str, Any]] = []
    for digest, members in sorted(by_hash.items()):
        if len(members) > 1:
            for member in members:
                member["duplicate_group_sha256"] = digest
                member["is_duplicate_content"] = True
            groups.append(
                {
                    "sha256": digest,
                    "count": len(members),
                    "document_ids": [m["document_id"] for m in members],
                    "relative_paths": [m["relative_path"] for m in members],
                }
            )
    return groups


def build_review_queue(
    pages: Sequence[Mapping[str, Any]],
    documents: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Create review queue entries for failed docs/pages and pages with pending checks."""
    queue: list[dict[str, Any]] = []

    for doc in documents:
        if doc.get("status") == "failed":
            queue.append(
                {
                    "record_type": "document_failure",
                    "page_id": None,
                    "document_id": doc["document_id"],
                    "filename": doc["filename"],
                    "relative_path": doc["relative_path"],
                    "pdf_page": None,
                    "routes": ["review"],
                    "reason_codes": ["document_open_failed"],
                    "pending_checks": ["repair_or_unlock_source_pdf"],
                    "uncertainty_notes": [str(doc.get("error") or "Failed to open PDF")],
                    "recommended_followup": "Inspect corrupt or password-protected source PDF manually before Phase 2.",
                }
            )

    for page in pages:
        routes = list(page.get("routes") or [])
        pending_checks = list(page.get("pending_checks") or [])
        status = page.get("status")
        if status == "failed" or "review" in routes or pending_checks:
            if status == "failed":
                followup = "Inspect page load/extraction failure before Phase 2."
            elif "ocr" in routes:
                followup = "Run Phase 2 layout detection and PaddleOCR-VL-1.6, then verify readability."
            elif "table" in routes:
                followup = "Verify table boundaries with pdfplumber/Docling Heron ONNX in Phase 2."
            elif "visual" in routes:
                followup = "Confirm figure/chart crops with Docling Heron ONNX and PaddleOCR-VL-1.6."
            else:
                followup = "Review low-text or uncertain page before skipping in Phase 2."

            queue.append(
                {
                    "record_type": "page",
                    "page_id": page["page_id"],
                    "document_id": page["document_id"],
                    "filename": page["filename"],
                    "relative_path": page["relative_path"],
                    "page_index": page.get("page_index"),
                    "pdf_page": page.get("pdf_page"),
                    "printed_page": page.get("printed_page"),
                    "status": status,
                    "routes": routes,
                    "content_candidates": list(page.get("content_candidates") or []),
                    "reason_codes": list(page.get("reason_codes") or []),
                    "pending_checks": pending_checks,
                    "uncertainty_notes": list(page.get("uncertainty_notes") or []),
                    "recommended_followup": followup,
                }
            )

    return queue


def _get_peak_rss_mb() -> float | None:
    try:
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    except Exception:
        return None


def build_summary(
    run_id: str,
    documents: Sequence[Mapping[str, Any]],
    pages: Sequence[Mapping[str, Any]],
    config: InspectionConfig,
    elapsed_seconds: float,
    duplicate_groups: Sequence[Mapping[str, Any]] | None = None,
    review_queue: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate corpus-level and per-document inspection statistics."""
    route_counts: Counter[str] = Counter()
    content_candidate_counts: Counter[str] = Counter()
    text_source_counts: Counter[str] = Counter()
    reason_code_counts: Counter[str] = Counter()

    low_text_pages = 0
    failed_pages = 0
    inspected_pages = 0
    chart_caption_pages = 0
    table_caption_pages = 0

    per_doc_pages: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for page in pages:
        per_doc_pages[str(page["document_id"])].append(page)
        if page.get("status") == "inspected":
            inspected_pages += 1
        else:
            failed_pages += 1
        if page.get("low_text_flag") is True:
            low_text_pages += 1
        if page.get("has_chart_caption_match"):
            chart_caption_pages += 1
        if page.get("has_table_caption_match"):
            table_caption_pages += 1

        text_source = str(page.get("text_source") or "unknown")
        text_source_counts[text_source] += 1

        for route in page.get("routes") or []:
            route_counts[str(route)] += 1
        for candidate in page.get("content_candidates") or []:
            content_candidate_counts[str(candidate)] += 1
        for code in page.get("reason_codes") or []:
            reason_code_counts[str(code)] += 1

    per_document: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for doc in documents:
        doc_id = str(doc["document_id"])
        doc_pages = per_doc_pages.get(doc_id, [])
        doc_routes: Counter[str] = Counter()
        doc_candidates: Counter[str] = Counter()
        for p in doc_pages:
            for r in p.get("routes") or []:
                doc_routes[str(r)] += 1
            for c in p.get("content_candidates") or []:
                doc_candidates[str(c)] += 1

        per_document.append(
            {
                "document_id": doc_id,
                "filename": doc["filename"],
                "relative_path": doc["relative_path"],
                "status": doc["status"],
                "page_count": doc["page_count"],
                "inspected_page_count": doc["inspected_page_count"],
                "failed_page_count": doc["failed_page_count"],
                "low_text_pages": sum(1 for p in doc_pages if p.get("low_text_flag") is True),
                "route_counts": dict(sorted(doc_routes.items())),
                "content_candidate_counts": dict(sorted(doc_candidates.items())),
                "error": doc.get("error"),
            }
        )
        if doc.get("error"):
            errors.append(
                {
                    "scope": "document",
                    "document_id": doc_id,
                    "relative_path": doc["relative_path"],
                    "error": doc["error"],
                }
            )

    for page in pages:
        if page.get("error"):
            errors.append(
                {
                    "scope": "page",
                    "page_id": page["page_id"],
                    "document_id": page["document_id"],
                    "pdf_page": page.get("pdf_page"),
                    "error": page["error"],
                }
            )

    opened_docs = sum(1 for d in documents if d.get("status") != "failed")
    failed_docs = sum(1 for d in documents if d.get("status") == "failed")
    queue_items = list(review_queue) if review_queue is not None else build_review_queue(pages, documents)

    return {
        "run_id": run_id,
        "generated_at_utc": _utc_now_iso(),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "peak_rss_mb": _get_peak_rss_mb(),
        "config": config.to_dict(),
        "totals": {
            "discovered_pdfs": len(documents),
            "opened_pdfs": opened_docs,
            "failed_pdfs": failed_docs,
            "duplicate_groups": len(duplicate_groups or []),
            "total_pages": len(pages),
            "inspected_pages": inspected_pages,
            "failed_pages": failed_pages,
            "low_text_pages": low_text_pages,
            "chart_caption_pages": chart_caption_pages,
            "table_caption_pages": table_caption_pages,
            "review_routed_pages": route_counts.get("review", 0),
            "review_queue_records": len(queue_items),
        },
        "text_source_counts": dict(sorted(text_source_counts.items())),
        "content_candidate_counts": dict(sorted(content_candidate_counts.items())),
        "route_counts": dict(sorted(route_counts.items())),
        "reason_code_counts": dict(sorted(reason_code_counts.items())),
        "per_document": per_document,
        "errors": errors,
    }


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _format_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def _format_jsonl(records: Sequence[Mapping[str, Any]]) -> str:
    if not records:
        return ""
    return "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)


def write_artifacts(results: Mapping[str, Any], output_dir: Path) -> dict[str, Path]:
    """Atomically write Phase 1 inspection artifacts in UTF-8 JSON/JSONL formats."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_id = str(results["run_id"])
    doc_inventory_payload = {
        "run_id": run_id,
        "generated_at_utc": results["summary"]["generated_at_utc"],
        "input_dir": str(results["summary"]["config"]["input_dir"]),
        "total_documents": len(results["documents"]),
        "duplicate_groups": results["duplicate_groups"],
        "documents": results["documents"],
    }

    page_records_with_run = [
        {"run_id": run_id, **page} for page in results["pages"]
    ]
    review_records_with_run = [
        {"run_id": run_id, **item} for item in results["review_queue"]
    ]

    paths: dict[str, Path] = {
        "document_inventory": out_dir / "document_inventory.json",
        "page_inventory": out_dir / "page_inventory.jsonl",
        "review_queue": out_dir / "review_queue.jsonl",
        "inspection_summary": out_dir / "inspection_summary.json",
    }

    _atomic_write_text(paths["document_inventory"], _format_json(doc_inventory_payload))
    _atomic_write_text(paths["page_inventory"], _format_jsonl(page_records_with_run))
    _atomic_write_text(paths["review_queue"], _format_jsonl(review_records_with_run))

    if "evaluation" in results and results["evaluation"] is not None:
        paths["evaluation"] = out_dir / "evaluation.json"
        _atomic_write_text(paths["evaluation"], _format_json(results["evaluation"]))

    # Write inspection_summary.json last as the completion marker.
    _atomic_write_text(paths["inspection_summary"], _format_json(results["summary"]))

    return paths


def inspect_corpus(
    config: InspectionConfig | None = None,
    write_output: bool = True,
    run_evaluation: bool = True,
) -> dict[str, Any]:
    """Run full Phase 1 inspection across input_dir and optionally write local artifacts."""
    cfg = config or InspectionConfig()
    run_id = uuid.uuid4().hex
    started = time.perf_counter()

    pdf_paths = discover_pdfs(cfg.input_dir, cfg)
    if not pdf_paths:
        raise FileNotFoundError(
            f"No PDF files found under input directory: {cfg.input_dir}"
        )
    documents: list[dict[str, Any]] = []
    pages: list[dict[str, Any]] = []

    for pdf_path in pdf_paths:
        doc_record, doc_pages = inspect_document(pdf_path, input_dir=cfg.input_dir, config=cfg)
        documents.append(doc_record)
        pages.extend(doc_pages)

    duplicate_groups = _build_duplicate_groups(documents)
    review_queue = build_review_queue(pages, documents)
    elapsed_seconds = time.perf_counter() - started

    summary = build_summary(
        run_id=run_id,
        documents=documents,
        pages=pages,
        config=cfg,
        elapsed_seconds=elapsed_seconds,
        duplicate_groups=duplicate_groups,
        review_queue=review_queue,
    )

    results: dict[str, Any] = {
        "run_id": run_id,
        "documents": documents,
        "duplicate_groups": duplicate_groups,
        "pages": pages,
        "review_queue": review_queue,
        "summary": summary,
        "evaluation": None,
    }

    if run_evaluation:
        from src.inspection.evaluation import evaluate_corpus

        results["evaluation"] = evaluate_corpus(
            run_id=run_id,
            documents=documents,
            pages=pages,
            config=cfg,
        )

    if write_output:
        results["artifact_paths"] = {
            key: str(val) for key, val in write_artifacts(results, cfg.output_dir).items()
        }

    return results


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1 dataset inspection, profiling, routing, and evaluation."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("Data"),
        help="Read-only input directory containing source PDFs (default: Data).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/inspection"),
        help="Output directory for Phase 1 artifacts (default: artifacts/inspection).",
    )
    parser.add_argument(
        "--low-text-threshold",
        type=int,
        default=50,
        help="Stripped character threshold for the initial low-text flag (default: 50).",
    )
    parser.add_argument(
        "--no-eval",
        action="store_true",
        help="Skip writing evaluation.json.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Phase 1 inspection."""
    args = _parse_args(argv)
    _configure_logging(args.verbose)

    config = InspectionConfig(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        low_text_char_threshold=args.low_text_threshold,
    )
    LOGGER.info("Starting Phase 1 inspection on %s", config.input_dir)
    try:
        results = inspect_corpus(
            config=config,
            write_output=True,
            run_evaluation=not args.no_eval,
        )
    except (FileNotFoundError, NotADirectoryError) as exc:
        LOGGER.error("Input validation failed: %s", exc)
        return 1
    totals = results["summary"]["totals"]
    LOGGER.info(
        "Completed run_id=%s in %.2fs: pdfs=%d opened=%d failed=%d pages=%d low_text=%d review_queue=%d",
        results["run_id"],
        results["summary"]["elapsed_seconds"],
        totals["discovered_pdfs"],
        totals["opened_pdfs"],
        totals["failed_pdfs"],
        totals["total_pages"],
        totals["low_text_pages"],
        totals["review_queue_records"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
