"""Typed records, Phase 1 inventory adapters, run inspection, and schema validation."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from src.extraction.config import BBOX_SPACE, SCHEMA_VERSION
from src.extraction.geometry import Box, validate_page_box
from src.inspection.pdf_inspector import hash_file

PageStatus = Literal["complete", "needs_review", "failed", "skipped_blank"]
VerificationStatus = Literal["extracted", "verified", "needs_review"]
ValueType = Literal["exact_label", "estimate", "range", "unresolved"]
LocationPrecision = Literal["cell", "word", "region", "table", "page"]

VALID_PAGE_STATUSES: tuple[str, ...] = ("complete", "needs_review", "failed", "skipped_blank")
VALID_VERIFICATION_STATUSES: tuple[str, ...] = ("extracted", "verified", "needs_review")
VALID_VALUE_TYPES: tuple[str, ...] = ("exact_label", "estimate", "range", "unresolved")
VALID_LOCATION_PRECISIONS: tuple[str, ...] = ("cell", "word", "region", "table", "page")

PRACTICE_FILE_TOKENS: tuple[str, ...] = ("practice_questions", "practice_answers")


class ExtractionError(RuntimeError):
    """Base error for Phase 2 extraction failures."""


class MissingDependencyError(ExtractionError):
    """Raised when a configured model backend package is not installed."""


class ModelUnavailableError(ExtractionError):
    """Raised when configured model weights/runtime cannot be loaded."""


class IncompatibleCheckpointError(ExtractionError):
    """Raised when attempting to resume with mismatched config/model/schema fingerprints."""


@dataclass(frozen=True)
class ValidatedDocument:
    """Validated Phase 1 source document mapped for Phase 2 processing."""

    document_id: str
    filename: str
    relative_path: str
    source_path: Path
    expected_sha256: str
    observed_sha256: str | None
    size_bytes: int
    page_count: int | None
    phase1_status: str
    is_readable: bool
    integrity_status: str  # ok | missing | changed | unreadable | duplicate
    error: str | None = None


@dataclass(frozen=True)
class ValidatedInputs:
    """Result of Stage 2.1 input and Phase 1 inventory validation."""

    inspection_run_id: str | None
    documents: dict[str, ValidatedDocument]
    pages: list[dict[str, Any]]
    review_queue_by_page_id: dict[str, dict[str, Any]]
    missing_documents: list[str] = field(default_factory=list)
    changed_documents: list[str] = field(default_factory=list)
    unreadable_documents: list[str] = field(default_factory=list)
    duplicate_groups: list[dict[str, Any]] = field(default_factory=list)
    orphan_pages: list[str] = field(default_factory=list)
    duplicate_page_keys: list[tuple[str, int]] = field(default_factory=list)
    excluded_practice_records: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return (
            not self.missing_documents
            and not self.changed_documents
            and not self.unreadable_documents
            and not self.orphan_pages
            and not self.duplicate_page_keys
            and not self.excluded_practice_records
            and len(self.documents) > 0
        )

    def summary(self) -> dict[str, Any]:
        return {
            "inspection_run_id": self.inspection_run_id,
            "document_count": len(self.documents),
            "page_count": len(self.pages),
            "missing_documents": list(self.missing_documents),
            "changed_documents": list(self.changed_documents),
            "unreadable_documents": list(self.unreadable_documents),
            "duplicate_groups": list(self.duplicate_groups),
            "orphan_pages": list(self.orphan_pages),
            "duplicate_page_keys": [list(pair) for pair in self.duplicate_page_keys],
            "excluded_practice_records": list(self.excluded_practice_records),
            "is_valid": self.is_valid,
        }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            records.append(json.loads(stripped))
    return records


def _adapt_phase1_page(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize Phase 1 page_inventory fields into one consistent Phase 2 adapter."""
    geom = raw.get("geometry") or {}
    return {
        "page_id": str(raw["page_id"]),
        "document_id": str(raw["document_id"]),
        "filename": str(raw["filename"]),
        "relative_path": str(raw.get("relative_path") or raw["filename"]),
        "page_index": int(raw["page_index"]),
        "pdf_page": int(raw["pdf_page"]),
        "printed_page": raw.get("printed_page"),
        "width_pt": geom.get("width_pt"),
        "height_pt": geom.get("height_pt"),
        "rotation_deg": int(geom.get("rotation_deg") or 0),
        "coordinate_convention": geom.get("coordinate_convention") or BBOX_SPACE,
        "text_source": raw.get("text_source") or "unknown",
        "stripped_char_count": raw.get("stripped_char_count"),
        "low_text_flag": bool(raw.get("low_text_flag", False)),
        "text_quality": raw.get("text_quality") or "unknown",
        "content_candidates": list(raw.get("content_candidates") or []),
        "candidate_identifiers": list(raw.get("candidate_identifiers") or []),
        "chart_captions": list(raw.get("chart_captions") or []),
        "table_captions": list(raw.get("table_captions") or []),
        "routes": list(raw.get("routes") or ["layout"]),
        "reason_codes": list(raw.get("reason_codes") or []),
        "pending_checks": list(raw.get("pending_checks") or []),
        "phase1_status": raw.get("status") or "inspected",
        "phase1_error": raw.get("error"),
    }


def validate_inputs(
    inspection_dir: Path,
    input_dir: Path,
    verify_hashes: bool = True,
) -> ValidatedInputs:
    """Stage 2.1: Validate Phase 1 inventories against source PDFs without modifying sources."""
    insp_dir = Path(inspection_dir)
    src_root = Path(input_dir)

    doc_inv_path = insp_dir / "document_inventory.json"
    page_inv_path = insp_dir / "page_inventory.jsonl"
    review_path = insp_dir / "review_queue.jsonl"

    if not doc_inv_path.exists():
        raise FileNotFoundError(f"Missing Phase 1 document inventory: {doc_inv_path}")
    if not page_inv_path.exists():
        raise FileNotFoundError(f"Missing Phase 1 page inventory: {page_inv_path}")

    doc_payload = json.loads(doc_inv_path.read_text(encoding="utf-8"))
    raw_docs = list(doc_payload.get("documents") or [])
    raw_pages = _read_jsonl(page_inv_path)
    review_items = _read_jsonl(review_path)

    review_by_page_id: dict[str, dict[str, Any]] = {}
    for item in review_items:
        pid = item.get("page_id")
        if pid:
            review_by_page_id[str(pid)] = item

    documents: dict[str, ValidatedDocument] = {}
    missing_docs: list[str] = []
    changed_docs: list[str] = []
    unreadable_docs: list[str] = []
    excluded_practice: list[str] = []
    hash_groups: dict[str, list[str]] = defaultdict(list)

    for raw_doc in raw_docs:
        rel_path = str(raw_doc.get("relative_path") or raw_doc["filename"])
        lowered = rel_path.lower()
        if any(tok in lowered for tok in PRACTICE_FILE_TOKENS):
            excluded_practice.append(rel_path)
            continue

        doc_id = str(raw_doc["document_id"])
        source_path = (src_root / rel_path).resolve()
        expected_sha = str(raw_doc.get("sha256") or "")
        observed_sha: str | None = None
        integrity_status = "ok"
        is_readable = True
        error_msg = raw_doc.get("error")

        if not source_path.exists() or not source_path.is_file():
            integrity_status = "missing"
            is_readable = False
            missing_docs.append(rel_path)
        else:
            try:
                if verify_hashes:
                    observed_sha = hash_file(source_path)
                    if expected_sha and observed_sha != expected_sha:
                        integrity_status = "changed"
                        changed_docs.append(rel_path)
                else:
                    observed_sha = expected_sha
            except OSError as exc:
                integrity_status = "unreadable"
                is_readable = False
                error_msg = f"{type(exc).__name__}: {exc}"
                unreadable_docs.append(rel_path)

        if raw_doc.get("status") == "failed":
            is_readable = False
            if integrity_status == "ok":
                integrity_status = "unreadable"
                unreadable_docs.append(rel_path)

        if observed_sha:
            hash_groups[observed_sha].append(rel_path)

        documents[doc_id] = ValidatedDocument(
            document_id=doc_id,
            filename=str(raw_doc["filename"]),
            relative_path=rel_path,
            source_path=source_path,
            expected_sha256=expected_sha,
            observed_sha256=observed_sha,
            size_bytes=int(raw_doc.get("size_bytes") or 0),
            page_count=raw_doc.get("page_count"),
            phase1_status=str(raw_doc.get("status") or "unknown"),
            is_readable=is_readable,
            integrity_status=integrity_status,
            error=error_msg,
        )

    duplicate_groups = [
        {"sha256": digest, "relative_paths": sorted(paths)}
        for digest, paths in sorted(hash_groups.items())
        if len(paths) > 1
    ]

    adapted_pages: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int]] = set()
    dup_keys: list[tuple[str, int]] = []
    orphan_pages: list[str] = []

    for raw_page in raw_pages:
        page = _adapt_phase1_page(raw_page)
        lowered = page["relative_path"].lower()
        if any(tok in lowered for tok in PRACTICE_FILE_TOKENS):
            excluded_practice.append(page["page_id"])
            continue
        doc_id = page["document_id"]
        pdf_page = page["pdf_page"]
        if doc_id not in documents:
            orphan_pages.append(page["page_id"])
        key = (doc_id, pdf_page)
        if key in seen_keys:
            dup_keys.append(key)
        seen_keys.add(key)
        adapted_pages.append(page)

    adapted_pages.sort(key=lambda p: (p["relative_path"], p["pdf_page"]))

    return ValidatedInputs(
        inspection_run_id=doc_payload.get("run_id"),
        documents=documents,
        pages=adapted_pages,
        review_queue_by_page_id=review_by_page_id,
        missing_documents=missing_docs,
        changed_documents=changed_docs,
        unreadable_documents=unreadable_docs,
        duplicate_groups=duplicate_groups,
        orphan_pages=orphan_pages,
        duplicate_page_keys=dup_keys,
        excluded_practice_records=excluded_practice,
    )


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def inspect_run(run_dir: Path) -> dict[str, Any]:
    """Read-only inspection of a Phase 2 run directory, checkpoints, and worker state."""
    target = Path(run_dir)
    if not target.exists():
        return {
            "run_dir": str(target),
            "status": "not_started",
            "manifest_present": False,
            "committed_pages": 0,
            "latest_committed_page": None,
            "recent_errors": [],
            "active_pid": None,
        }

    manifest_path = target / "manifest.json"
    manifest: dict[str, Any] | None = None
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = None

    pid_file = target / "worker.pid"
    active_pid: int | None = None
    worker_alive = False
    if pid_file.exists():
        try:
            candidate_pid = int(pid_file.read_text(encoding="utf-8").strip())
            if _pid_is_alive(candidate_pid):
                active_pid = candidate_pid
                worker_alive = True
        except Exception:
            active_pid = None

    page_status_rows = _read_jsonl(target / "page_status.jsonl")
    error_rows = _read_jsonl(target / "errors.jsonl")

    committed_markers = sorted((target / "pages").glob("*/*/committed.ok")) if (target / "pages").exists() else []
    latest_committed: str | None = None
    if committed_markers:
        newest = max(committed_markers, key=lambda p: p.stat().st_mtime)
        latest_committed = f"{newest.parent.parent.name}/{newest.parent.name}"

    expected_pages = int((manifest or {}).get("expected_page_count") or 0)
    if worker_alive:
        status = "active"
    elif manifest is None:
        status = "unknown"
    elif expected_pages > 0 and len(committed_markers) >= expected_pages:
        has_failed = any(row.get("status") == "failed" for row in page_status_rows)
        status = "failed" if has_failed else "completed"
    elif len(committed_markers) > 0:
        status = "incomplete"
    else:
        status = "unknown"

    return {
        "run_dir": str(target),
        "status": status,
        "manifest_present": manifest is not None,
        "run_id": (manifest or {}).get("run_id"),
        "schema_version": (manifest or {}).get("schema_version"),
        "config_fingerprint": (manifest or {}).get("config_fingerprint"),
        "expected_page_count": expected_pages,
        "committed_pages": len(committed_markers),
        "latest_committed_page": latest_committed,
        "error_count": len(error_rows),
        "recent_errors": error_rows[-5:],
        "active_pid": active_pid,
    }


def validate_evidence_record(
    record: Mapping[str, Any],
    page_width: float | None = None,
    page_height: float | None = None,
) -> dict[str, Any]:
    """Validate required fields, coordinate space, and bounding box invariants of an evidence record."""
    required_keys = (
        "evidence_id",
        "document_id",
        "filename",
        "pdf_page",
        "printed_page",
        "region_id",
        "type",
        "raw_text",
        "bbox",
        "bbox_space",
        "location_precision",
        "method",
        "verification_status",
    )
    missing = [key for key in required_keys if key not in record]
    if missing:
        raise ValueError(f"Evidence record missing required keys: {missing}")

    if int(record["pdf_page"]) < 1:
        raise ValueError(f"pdf_page must be >= 1, got {record['pdf_page']}")
    if record["bbox_space"] != BBOX_SPACE:
        raise ValueError(f"Unexpected bbox_space: {record['bbox_space']!r}")
    if record["location_precision"] not in VALID_LOCATION_PRECISIONS:
        raise ValueError(f"Invalid location_precision: {record['location_precision']!r}")
    if record["verification_status"] not in VALID_VERIFICATION_STATUSES:
        raise ValueError(f"Invalid verification_status: {record['verification_status']!r}")

    bbox = record["bbox"]
    if bbox is not None:
        if len(bbox) != 4:
            raise ValueError(f"Expected 4-element bbox, got {bbox!r}")
        box: Box = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        if page_width is not None and page_height is not None:
            validate_page_box(box, page_width, page_height)

    out = dict(record)
    out.setdefault("schema_version", SCHEMA_VERSION)
    return out


def make_evidence_id(document_id: str, pdf_page: int, region_id: str, item_tag: str) -> str:
    """Create a deterministic, collision-free evidence identifier."""
    return f"{document_id}-p{pdf_page:04d}-{region_id}-{item_tag}"


def make_error_record(
    *,
    run_id: str,
    document_id: str,
    pdf_page: int | None,
    stage: str,
    error_type: str,
    message: str,
    region_id: str | None = None,
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a structured Phase 2 error record without leaking full page text or secrets."""
    return {
        "run_id": run_id,
        "document_id": document_id,
        "pdf_page": pdf_page,
        "region_id": region_id,
        "stage": stage,
        "error_type": error_type,
        "message": message,
        "context": dict(context or {}),
    }
