"""Stage 2.6: Atomic per-page checkpoints, manifest management, and deterministic JSONL rebuilds."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.extraction.config import SCHEMA_VERSION, ExtractionConfig
from src.extraction.contracts import (
    VALID_PAGE_STATUSES,
    IncompatibleCheckpointError,
    ValidatedInputs,
    validate_evidence_record,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_text(target: Path, content: str) -> None:
    """Write UTF-8 text atomically via temp file + fsync + os.replace."""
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
    return "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records)


def page_dir(run_dir: Path, document_id: str, pdf_page: int) -> Path:
    """Return canonical per-page checkpoint directory `pages/<document_id>/<page>/`."""
    return Path(run_dir) / "pages" / document_id / f"{pdf_page:04d}"


def build_manifest(
    *,
    run_id: str,
    validated_inputs: ValidatedInputs,
    config: ExtractionConfig,
    models_info: Mapping[str, Any],
) -> dict[str, Any]:
    """Freeze run manifest with source hashes, config fingerprint, schema, and model versions."""
    return {
        "run_id": run_id,
        "created_at_utc": _utc_now_iso(),
        "schema_version": config.schema_version,
        "code_version": config.code_version,
        "config_fingerprint": config.compute_fingerprint(),
        "inspection_run_id": validated_inputs.inspection_run_id,
        "expected_document_count": len(validated_inputs.documents),
        "expected_page_count": len(validated_inputs.pages),
        "config": config.to_dict(),
        "models": dict(models_info),
        "documents": {
            doc_id: {
                "filename": doc.filename,
                "relative_path": doc.relative_path,
                "sha256": doc.observed_sha256 or doc.expected_sha256,
                "size_bytes": doc.size_bytes,
                "page_count": doc.page_count,
            }
            for doc_id, doc in sorted(validated_inputs.documents.items())
        },
    }


def write_manifest(run_dir: Path, manifest: Mapping[str, Any]) -> Path:
    target = Path(run_dir) / "manifest.json"
    atomic_write_text(target, _format_json(manifest))
    return target


def verify_manifest_for_resume(run_dir: Path, config: ExtractionConfig) -> dict[str, Any]:
    """Ensure manifest exists and matches config/schema fingerprint before resuming."""
    manifest_path = Path(run_dir) / "manifest.json"
    if not manifest_path.exists():
        raise IncompatibleCheckpointError(f"Cannot resume: missing manifest at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != config.schema_version:
        raise IncompatibleCheckpointError(
            f"Schema version mismatch: manifest={manifest.get('schema_version')}, current={config.schema_version}"
        )
    if manifest.get("config_fingerprint") != config.compute_fingerprint():
        raise IncompatibleCheckpointError(
            f"Config/model fingerprint mismatch: manifest={manifest.get('config_fingerprint')}, current={config.compute_fingerprint()}"
        )
    return manifest


def _validate_page_payload(run_dir: Path, payload: Mapping[str, Any]) -> None:
    status = payload.get("status")
    if status not in VALID_PAGE_STATUSES:
        raise ValueError(f"Invalid page terminal status: {status!r}")
    width = payload.get("width_pt")
    height = payload.get("height_pt")
    seen_ids: set[str] = set()
    for ev in payload.get("evidence") or []:
        ev_id = str(ev["evidence_id"])
        if ev_id in seen_ids:
            raise ValueError(f"Duplicate evidence_id inside page payload: {ev_id}")
        seen_ids.add(ev_id)
        validate_evidence_record(
            ev,
            page_width=float(width) if width is not None else None,
            page_height=float(height) if height is not None else None,
        )
        crop_rel = ev.get("crop_path")
        if crop_rel is not None and not (Path(run_dir) / str(crop_rel)).exists():
            raise FileNotFoundError(f"Missing crop referenced by {ev_id}: {crop_rel}")


def commit_page(
    run_dir: Path,
    document_id: str,
    pdf_page: int,
    page_payload: Mapping[str, Any],
    config_fingerprint: str,
    source_sha256: str,
) -> Path:
    """Write page outputs to temp files, validate them, and commit completion marker last."""
    pdir = page_dir(run_dir, document_id, pdf_page)
    pdir.mkdir(parents=True, exist_ok=True)
    _validate_page_payload(run_dir, page_payload)

    result_path = pdir / "page_result.json"
    atomic_write_text(result_path, _format_json(page_payload))

    marker_payload = {
        "document_id": document_id,
        "pdf_page": pdf_page,
        "status": page_payload["status"],
        "source_sha256": source_sha256,
        "config_fingerprint": config_fingerprint,
        "schema_version": SCHEMA_VERSION,
        "evidence_count": len(page_payload.get("evidence") or []),
        "committed_at_utc": _utc_now_iso(),
    }
    marker_path = pdir / "committed.ok"
    atomic_write_text(marker_path, _format_json(marker_payload))
    return marker_path


def is_page_checkpoint_valid(
    run_dir: Path,
    document_id: str,
    pdf_page: int,
    config_fingerprint: str,
    source_sha256: str,
    *,
    retry_failed: bool = True,
) -> bool:
    """Return True iff committed marker, source hash, config fingerprint, and payload validate."""
    pdir = page_dir(run_dir, document_id, pdf_page)
    marker_path = pdir / "committed.ok"
    result_path = pdir / "page_result.json"
    if not marker_path.exists() or not result_path.exists():
        return False
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if marker.get("schema_version") != SCHEMA_VERSION:
            return False
        if marker.get("config_fingerprint") != config_fingerprint:
            return False
        if marker.get("source_sha256") != source_sha256:
            return False
        if retry_failed and marker.get("status") == "failed":
            return False
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        _validate_page_payload(run_dir, payload)
        return True
    except Exception:
        return False


def rebuild_aggregates(run_dir: Path) -> dict[str, Path]:
    """Rebuild aggregate JSONL files from committed page records in deterministic order."""
    root = Path(run_dir)
    pages_root = root / "pages"
    committed_payloads: list[dict[str, Any]] = []

    if pages_root.exists():
        for marker in sorted(pages_root.glob("*/*/committed.ok")):
            result_file = marker.parent / "page_result.json"
            if not result_file.exists():
                continue
            payload = json.loads(result_file.read_text(encoding="utf-8"))
            committed_payloads.append(payload)

    committed_payloads.sort(
        key=lambda p: (str(p.get("relative_path") or p["document_id"]), int(p["pdf_page"]))
    )

    evidence_rows: list[dict[str, Any]] = []
    status_rows: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []
    seen_evidence_ids: set[str] = set()

    for payload in committed_payloads:
        doc_id = str(payload["document_id"])
        pdf_page = int(payload["pdf_page"])
        status_rows.append(
            {
                "document_id": doc_id,
                "filename": payload["filename"],
                "relative_path": payload.get("relative_path"),
                "pdf_page": pdf_page,
                "printed_page": payload.get("printed_page"),
                "status": payload["status"],
                "routes": payload.get("routes") or [],
                "region_count": len(payload.get("regions") or []),
                "evidence_count": len(payload.get("evidence") or []),
                "elapsed_ms": payload.get("elapsed_ms"),
                "peak_rss_mb": payload.get("peak_rss_mb"),
                "peak_vram_mb": payload.get("peak_vram_mb"),
                "reason": payload.get("reason"),
            }
        )

        for ev in payload.get("evidence") or []:
            ev_id = str(ev["evidence_id"])
            if ev_id in seen_evidence_ids:
                raise ValueError(f"Duplicate evidence_id across committed pages: {ev_id}")
            seen_evidence_ids.add(ev_id)
            crop_rel = ev.get("crop_path")
            if crop_rel is not None and not (root / str(crop_rel)).exists():
                raise FileNotFoundError(f"Missing crop file referenced by {ev_id}: {crop_rel}")
            evidence_rows.append(ev)
            if ev.get("verification_status") == "needs_review":
                review_rows.append(
                    {
                        "scope": "evidence",
                        "evidence_id": ev_id,
                        "document_id": doc_id,
                        "filename": payload["filename"],
                        "pdf_page": pdf_page,
                        "region_id": ev.get("region_id"),
                        "type": ev.get("type"),
                        "crop_path": crop_rel,
                        "reason": ev.get("reason") or "needs_review",
                    }
                )

        if payload["status"] in {"needs_review", "failed"}:
            review_rows.append(
                {
                    "scope": "page",
                    "evidence_id": None,
                    "document_id": doc_id,
                    "filename": payload["filename"],
                    "pdf_page": pdf_page,
                    "region_id": None,
                    "type": "page_disposition",
                    "crop_path": None,
                    "reason": payload.get("reason") or payload["status"],
                }
            )

        for err in payload.get("errors") or []:
            error_rows.append(err)

    paths = {
        "evidence": root / "evidence.jsonl",
        "page_status": root / "page_status.jsonl",
        "review_queue": root / "review_queue.jsonl",
        "errors": root / "errors.jsonl",
    }
    atomic_write_text(paths["evidence"], _format_jsonl(evidence_rows))
    atomic_write_text(paths["page_status"], _format_jsonl(status_rows))
    atomic_write_text(paths["review_queue"], _format_jsonl(review_rows))
    atomic_write_text(paths["errors"], _format_jsonl(error_rows))
    return paths
