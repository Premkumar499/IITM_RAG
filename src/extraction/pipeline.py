"""Phase 2 multimodal extraction orchestrator, bounded execution, and CLI."""

from __future__ import annotations

import argparse
import gc
import logging
import os
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.extraction.config import ExtractionConfig
from src.extraction.contracts import (
    MissingDependencyError,
    ModelUnavailableError,
    ValidatedDocument,
    ValidatedInputs,
    inspect_run,
    make_error_record,
    validate_inputs,
)
from src.extraction.layout import LayoutDetectorAdapter, build_layout_detector, detect_regions, render_page
from src.extraction.storage import (
    build_manifest,
    commit_page,
    is_page_checkpoint_valid,
    page_dir,
    rebuild_aggregates,
    verify_manifest_for_resume,
    write_manifest,
)
from src.extraction.tables import PdfPlumberTableAdapter, link_continued_tables, reconstruct_table
from src.extraction.text import OcrAdapter, build_ocr_adapter, extract_native_text, recognize_scan
from src.extraction.visuals import (
    ChartParserAdapter,
    VlmFallbackAdapter,
    build_chart_adapter,
    build_vlm_fallback,
    parse_chart,
)

LOGGER = logging.getLogger("extraction.pipeline")

REFERENCE_SAMPLE_PAGES: tuple[tuple[str, int], ...] = (
    ("es2024-25_money_prices_ORGANIZER-MODIFIED.pdf", 54),
    ("annexure_scanned.pdf", 6),
    ("cag_report08_vivad_se_vishwas_p1-150.pdf", 98),
    ("es2023-24_state_economy_external.pdf", 61),
    ("kerala_budget_speech_2026-27.pdf", 120),
)


def _get_peak_vram_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return None


def _get_peak_rss_mb() -> float | None:
    try:
        import resource

        # ru_maxrss is KiB on Linux.
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    except Exception:
        return None


def _is_confirmed_blank_page(page_meta: Mapping[str, Any]) -> bool:
    reasons = set(page_meta.get("reason_codes") or [])
    candidates = set(page_meta.get("content_candidates") or [])
    stripped = int(page_meta.get("stripped_char_count") or 0)
    if "explicit_blank_notice" in reasons:
        return True
    if (
        candidates == {"blank_or_divider"}
        and stripped == 0
        and "no_visual_objects" in reasons
        and "ocr" not in (page_meta.get("routes") or [])
    ):
        return True
    return False


def reconcile_evidence(
    *,
    page_meta: Mapping[str, Any],
    regions: Sequence[Mapping[str, Any]],
    text_records: Sequence[Mapping[str, Any]],
    ocr_records: Sequence[Mapping[str, Any]],
    table_records: Sequence[Mapping[str, Any]],
    visual_records: Sequence[Mapping[str, Any]],
    errors: Sequence[Mapping[str, Any]],
    elapsed_ms: float,
) -> dict[str, Any]:
    """Combine stage outputs into a validated terminal page disposition."""
    all_evidence: list[dict[str, Any]] = []
    seen_text_keys: set[tuple[str, str]] = set()

    for rec in text_records:
        key = (str(rec["region_id"]), " ".join(str(rec.get("raw_text") or "").split()))
        seen_text_keys.add(key)
        all_evidence.append(dict(rec))

    for rec in ocr_records:
        key = (str(rec["region_id"]), " ".join(str(rec.get("raw_text") or "").split()))
        if rec.get("raw_text") and key in seen_text_keys:
            continue
        all_evidence.append(dict(rec))

    all_evidence.extend(dict(r) for r in table_records)
    all_evidence.extend(dict(r) for r in visual_records)

    has_needs_review = any(ev.get("verification_status") == "needs_review" for ev in all_evidence)
    has_errors = len(errors) > 0
    routes = list(page_meta.get("routes") or [])

    if has_errors and not all_evidence:
        status = "failed"
        reason = str(errors[0].get("message") or "stage_error")
    elif has_needs_review or "review" in routes or has_errors:
        status = "needs_review"
        reason = "unresolved_evidence_or_review_route"
    else:
        status = "complete"
        reason = None

    return {
        "document_id": page_meta["document_id"],
        "filename": page_meta["filename"],
        "relative_path": page_meta["relative_path"],
        "page_index": page_meta["page_index"],
        "pdf_page": page_meta["pdf_page"],
        "printed_page": page_meta.get("printed_page"),
        "width_pt": page_meta.get("width_pt"),
        "height_pt": page_meta.get("height_pt"),
        "rotation_deg": page_meta.get("rotation_deg"),
        "routes": routes,
        "status": status,
        "reason": reason,
        "elapsed_ms": round(elapsed_ms, 2),
        "peak_rss_mb": _get_peak_rss_mb(),
        "peak_vram_mb": _get_peak_vram_mb(),
        "regions": list(regions),
        "evidence": all_evidence,
        "errors": list(errors),
    }


def process_page(
    *,
    run_id: str,
    doc: ValidatedDocument,
    page_meta: Mapping[str, Any],
    run_dir: Path,
    config: ExtractionConfig,
    layout_detector: LayoutDetectorAdapter,
    ocr_adapter: OcrAdapter | None,
    chart_adapter: ChartParserAdapter | None,
    table_adapter: PdfPlumberTableAdapter | None,
    vlm_fallback: VlmFallbackAdapter | None,
) -> dict[str, Any]:
    """Execute Stages 2.2-2.5 for one page with bounded OOM retry and resource cleanup."""
    started = time.perf_counter()
    pdf_page = int(page_meta["pdf_page"])
    page_index = int(page_meta["page_index"])
    routes = list(page_meta.get("routes") or ["layout"])
    meta_with_run = {**page_meta, "run_id": run_id}

    if not doc.is_readable:
        err = make_error_record(
            run_id=run_id,
            document_id=doc.document_id,
            pdf_page=pdf_page,
            stage="input_validation",
            error_type="DocumentUnreadable",
            message=str(doc.error or f"Source document integrity={doc.integrity_status}"),
        )
        return {
            "document_id": doc.document_id,
            "filename": doc.filename,
            "relative_path": doc.relative_path,
            "page_index": page_index,
            "pdf_page": pdf_page,
            "printed_page": page_meta.get("printed_page"),
            "width_pt": page_meta.get("width_pt"),
            "height_pt": page_meta.get("height_pt"),
            "rotation_deg": page_meta.get("rotation_deg"),
            "routes": routes,
            "status": "failed",
            "reason": err["message"],
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "peak_rss_mb": _get_peak_rss_mb(),
            "peak_vram_mb": None,
            "regions": [],
            "evidence": [],
            "errors": [err],
        }

    if _is_confirmed_blank_page(page_meta):
        return {
            "document_id": doc.document_id,
            "filename": doc.filename,
            "relative_path": doc.relative_path,
            "page_index": page_index,
            "pdf_page": pdf_page,
            "printed_page": page_meta.get("printed_page"),
            "width_pt": page_meta.get("width_pt"),
            "height_pt": page_meta.get("height_pt"),
            "rotation_deg": page_meta.get("rotation_deg"),
            "routes": routes,
            "status": "skipped_blank",
            "reason": "confirmed_blank_page",
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "peak_rss_mb": _get_peak_rss_mb(),
            "peak_vram_mb": None,
            "regions": [],
            "evidence": [],
            "errors": [],
        }

    is_scan = "ocr" in routes or page_meta.get("text_source") == "image_only"
    initial_dpi = config.scan_render_dpi if is_scan else config.native_render_dpi
    pdir = page_dir(run_dir, doc.document_id, pdf_page)

    # At most one bounded retry on memory exhaustion at reduced DPI.
    dpi_attempts = [initial_dpi]
    if initial_dpi > 150:
        dpi_attempts.append(150)

    last_exc: Exception | None = None
    for attempt_idx, dpi in enumerate(dpi_attempts):
        rendered = None
        try:
            rendered = render_page(doc.source_path, page_index, dpi=dpi, document_id=doc.document_id)
            errors: list[dict[str, Any]] = []

            regions, layout_errors = detect_regions(
                rendered, meta_with_run, layout_detector, config, run_id=run_id
            )
            errors.extend(layout_errors)

            text_records: list[dict[str, Any]] = []
            if "native_text" in routes:
                txt_recs, txt_errs = extract_native_text(
                    doc.source_path, page_index, regions, meta_with_run
                )
                text_records.extend(txt_recs)
                errors.extend(txt_errs)

            ocr_records: list[dict[str, Any]] = []
            if "ocr" in routes:
                if ocr_adapter is None:
                    raise MissingDependencyError("OCR route required but no OCR adapter configured.")
                ocr_recs, ocr_errs = recognize_scan(
                    rendered, regions, ocr_adapter, meta_with_run, pdir, config
                )
                ocr_records.extend(ocr_recs)
                errors.extend(ocr_errs)

            table_records: list[dict[str, Any]] = []
            table_regions = [r for r in regions if r.get("label") == "table"]
            if "table" in routes and not table_regions:
                table_regions = [
                    {
                        "region_id": "tbl_page",
                        "label": "table",
                        "bbox": None,
                        "caption": (page_meta.get("table_captions") or [None])[0],
                    }
                ]
            for tbl_reg in table_regions:
                tbl_recs, tbl_errs = reconstruct_table(
                    doc.source_path,
                    page_index,
                    tbl_reg,
                    meta_with_run,
                    rendered=rendered,
                    ocr_adapter=ocr_adapter,
                    native_adapter=table_adapter,
                    crop_dir=pdir,
                    config=config,
                )
                table_records.extend(tbl_recs)
                errors.extend(tbl_errs)

            visual_records: list[dict[str, Any]] = []
            visual_regions = [
                r for r in regions if r.get("label") in {"chart", "picture"}
            ]
            if ("visual" in routes or visual_regions) and visual_regions:
                if chart_adapter is None:
                    raise MissingDependencyError(
                        "Visual/chart region detected but no chart adapter configured."
                    )
                for vis_reg in visual_regions:
                    vis_recs, vis_errs = parse_chart(
                        rendered,
                        vis_reg,
                        meta_with_run,
                        chart_adapter,
                        pdir,
                        config,
                        vlm_fallback=vlm_fallback,
                        pdf_path=doc.source_path,
                    )
                    visual_records.extend(vis_recs)
                    errors.extend(vis_errs)

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            LOGGER.info(
                "run_id=%s doc=%s page=%d stage=complete elapsed_ms=%.1f regions=%d",
                run_id,
                doc.document_id,
                pdf_page,
                elapsed_ms,
                len(regions),
            )
            return reconcile_evidence(
                page_meta=meta_with_run,
                regions=regions,
                text_records=text_records,
                ocr_records=ocr_records,
                table_records=table_records,
                visual_records=visual_records,
                errors=errors,
                elapsed_ms=elapsed_ms,
            )
        except MemoryError as exc:
            last_exc = exc
            LOGGER.warning(
                "run_id=%s doc=%s page=%d attempt=%d OOM at dpi=%d: %s",
                run_id,
                doc.document_id,
                pdf_page,
                attempt_idx + 1,
                dpi,
                exc,
            )
            gc.collect()
            continue
        except (MissingDependencyError, ModelUnavailableError) as exc:
            last_exc = exc
            break
        except Exception as exc:
            last_exc = exc
            break
        finally:
            if rendered is not None:
                rendered.close()

    assert last_exc is not None
    err = make_error_record(
        run_id=run_id,
        document_id=doc.document_id,
        pdf_page=pdf_page,
        stage="page_processing",
        error_type=type(last_exc).__name__,
        message=str(last_exc),
    )
    return {
        "document_id": doc.document_id,
        "filename": doc.filename,
        "relative_path": doc.relative_path,
        "page_index": page_index,
        "pdf_page": pdf_page,
        "printed_page": page_meta.get("printed_page"),
        "width_pt": page_meta.get("width_pt"),
        "height_pt": page_meta.get("height_pt"),
        "rotation_deg": page_meta.get("rotation_deg"),
        "routes": routes,
        "status": "failed",
        "reason": f"{type(last_exc).__name__}: {last_exc}",
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
        "peak_rss_mb": _get_peak_rss_mb(),
        "peak_vram_mb": None,
        "regions": [],
        "evidence": [],
        "errors": [err],
    }


def _select_target_pages(
    validated: ValidatedInputs,
    sample_only: bool,
    sample_pages: Sequence[tuple[str, int]] | None,
) -> list[dict[str, Any]]:
    if not sample_only and not sample_pages:
        return list(validated.pages)
    targets = set(sample_pages or REFERENCE_SAMPLE_PAGES)
    selected = [
        page
        for page in validated.pages
        if (page["filename"], int(page["pdf_page"])) in targets
    ]
    return selected


def run_extraction(
    config: ExtractionConfig,
    *,
    run_id: str | None = None,
    resume: bool = False,
    sample_only: bool = False,
    sample_pages: Sequence[tuple[str, int]] | None = None,
    layout_detector: LayoutDetectorAdapter | None = None,
    ocr_adapter: OcrAdapter | None = None,
    chart_adapter: ChartParserAdapter | None = None,
    table_adapter: PdfPlumberTableAdapter | None = None,
    vlm_fallback: VlmFallbackAdapter | None = None,
) -> dict[str, Any]:
    """Orchestrate Stages 2.1-2.6 with manifest freezing, safe checkpoints, and resume."""
    validated = validate_inputs(config.inspection_dir, config.input_dir, verify_hashes=True)
    target_pages = _select_target_pages(validated, sample_only=sample_only, sample_pages=sample_pages)

    effective_run_id = run_id or (
        "sample_" + uuid.uuid4().hex[:12] if sample_only else uuid.uuid4().hex[:16]
    )
    run_dir = config.output_root / effective_run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    layout = layout_detector or build_layout_detector(config)
    ocr = ocr_adapter or build_ocr_adapter(config)
    chart = chart_adapter or build_chart_adapter(config)
    table = table_adapter or PdfPlumberTableAdapter()
    vlm = vlm_fallback if vlm_fallback is not None else build_vlm_fallback(config)

    models_info = {
        "layout": {
            "name": getattr(layout, "model_name", config.layout_backend),
            "version": getattr(layout, "model_version", "unknown"),
            "device": getattr(layout, "device", config.device),
        },
        "ocr": {
            "name": getattr(ocr, "model_name", config.ocr_backend),
            "version": getattr(ocr, "model_version", "unknown"),
            "device": getattr(ocr, "device", config.device),
        },
        "chart": {
            "name": getattr(chart, "model_name", config.chart_backend),
            "version": getattr(chart, "model_version", "unknown"),
            "device": getattr(chart, "device", config.device),
        },
        "table": {"name": getattr(table, "model_name", config.table_backend)},
        "vlm_fallback": (
            {
                "name": getattr(vlm, "model_name", config.vlm_fallback_backend),
                "version": getattr(vlm, "model_version", "unknown"),
            }
            if vlm is not None
            else None
        ),
    }

    if resume and (run_dir / "manifest.json").exists():
        verify_manifest_for_resume(run_dir, config)
    else:
        manifest = build_manifest(
            run_id=effective_run_id,
            validated_inputs=validated,
            config=config,
            models_info=models_info,
        )
        manifest["expected_page_count"] = len(target_pages)
        manifest["sample_only"] = sample_only
        write_manifest(run_dir, manifest)

    pid_file = run_dir / "worker.pid"
    pid_file.write_text(str(os.getpid()), encoding="utf-8")

    fingerprint = config.compute_fingerprint()
    skipped_pages = 0
    processed_pages = 0
    table_summaries: list[dict[str, Any]] = []

    try:
        for page_meta in target_pages:
            doc_id = str(page_meta["document_id"])
            pdf_page = int(page_meta["pdf_page"])
            doc = validated.documents[doc_id]
            source_sha = doc.observed_sha256 or doc.expected_sha256

            if resume and is_page_checkpoint_valid(
                run_dir, doc_id, pdf_page, fingerprint, source_sha
            ):
                skipped_pages += 1
                continue

            page_payload = process_page(
                run_id=effective_run_id,
                doc=doc,
                page_meta=page_meta,
                run_dir=run_dir,
                config=config,
                layout_detector=layout,
                ocr_adapter=ocr,
                chart_adapter=chart,
                table_adapter=table,
                vlm_fallback=vlm,
            )
            commit_page(
                run_dir=run_dir,
                document_id=doc_id,
                pdf_page=pdf_page,
                page_payload=page_payload,
                config_fingerprint=fingerprint,
                source_sha256=source_sha,
            )
            processed_pages += 1

            for region in page_payload.get("regions") or []:
                if region.get("label") == "table":
                    table_summaries.append(
                        {
                            "document_id": doc_id,
                            "pdf_page": pdf_page,
                            "region_id": region["region_id"],
                            "title": region.get("caption") or (page_meta.get("table_captions") or [None])[0],
                            "headers": [],
                            "unit": None,
                        }
                    )

        aggregate_paths = rebuild_aggregates(run_dir)
        continued_tables = link_continued_tables(table_summaries) if table_summaries else []
    finally:
        pid_file.unlink(missing_ok=True)
        for adapter in (layout, ocr, chart, vlm):
            if adapter is not None and hasattr(adapter, "unload"):
                try:
                    adapter.unload()
                except Exception:
                    pass

    return {
        "run_id": effective_run_id,
        "run_dir": str(run_dir),
        "input_validation": validated.summary(),
        "processed_pages": processed_pages,
        "skipped_pages": skipped_pages,
        "continued_table_links": len(continued_tables),
        "aggregate_paths": {k: str(v) for k, v in aggregate_paths.items()},
    }


def _configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2 multimodal extraction pipeline (resumable, local files only)."
    )
    parser.add_argument("--input-dir", type=Path, default=Path("Data"))
    parser.add_argument("--inspection-dir", type=Path, default=Path("artifacts/inspection"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/extraction"))
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--resume", action="store_true", help="Resume an existing run_id from valid checkpoints.")
    parser.add_argument("--sample", action="store_true", help="Run only the 5-page reference sample.")
    parser.add_argument("--inspect-only", action="store_true", help="Read-only audit of an existing run directory.")
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--layout-backend", type=str, default="docling_heron_onnx", choices=("docling_heron_onnx", "pp_structure_v3"))
    parser.add_argument("--layout-model-dir", type=Path, default=None, help="Local directory containing Docling Heron ONNX weights.")
    parser.add_argument("--ocr-backend", type=str, default="paddleocr_vl_1_6", choices=("paddleocr_vl_1_6", "paddleocr"))
    parser.add_argument("--chart-backend", type=str, default="paddleocr_vl_1_6", choices=("paddleocr_vl_1_6", "pp_chart2table"))
    parser.add_argument("--no-vlm-fallback", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Phase 2 extraction and read-only run inspection."""
    import json

    args = _parse_args(argv)
    _configure_logging(args.verbose)

    if args.inspect_only:
        if not args.run_id:
            raise SystemExit("--run-id is required with --inspect-only")
        status = inspect_run(args.output_root / args.run_id)
        print(json.dumps(status, indent=2))
        return 0

    config = ExtractionConfig(
        input_dir=args.input_dir,
        inspection_dir=args.inspection_dir,
        output_root=args.output_root,
        layout_backend=args.layout_backend,
        layout_model_dir=args.layout_model_dir,
        ocr_backend=args.ocr_backend,
        chart_backend=args.chart_backend,
        vlm_fallback_backend=None if args.no_vlm_fallback else "qwen3_5_4b",
        device=args.device,
        cpu_workers=args.workers,
    )
    summary = run_extraction(
        config,
        run_id=args.run_id,
        resume=args.resume,
        sample_only=args.sample,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
