"""Pure classification and Phase 2 extraction routing rules (no I/O)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.inspection.config import InspectionConfig

ROUTE_ORDER: tuple[str, ...] = (
    "native_text",
    "layout",
    "table",
    "visual",
    "ocr",
    "review",
)


def _append_unique(target: list[str], value: str) -> None:
    if value and value not in target:
        target.append(value)


def classify_content(
    signals: Mapping[str, Any],
    config: InspectionConfig | None = None,
) -> dict[str, Any]:
    """Classify page text source and candidate content types from observed signals.

    Never fabricates missing signals, confidence scores, or coordinates.
    """
    cfg = config or InspectionConfig()
    reason_codes: list[str] = []
    content_candidates: list[str] = []
    pending_checks: list[str] = []
    uncertainty_notes: list[str] = []

    if signals.get("status") == "failed":
        _append_unique(reason_codes, "page_inspection_failed")
        _append_unique(content_candidates, "unknown")
        _append_unique(pending_checks, "investigate_page_inspection_error")
        _append_unique(
            uncertainty_notes,
            "Page inspection failed; text and visual signals are unavailable.",
        )
        return {
            "text_source": "unknown",
            "content_candidates": content_candidates,
            "reason_codes": reason_codes,
            "pending_checks": pending_checks,
            "uncertainty_notes": uncertainty_notes,
        }

    stripped_chars = int(signals.get("stripped_char_count") or 0)
    low_text_flag = bool(signals.get("low_text_flag", stripped_chars < cfg.low_text_char_threshold))
    text_quality = str(signals.get("text_quality") or "unknown")
    broken_signals = list(signals.get("broken_text_signals") or [])
    explicit_blank_notice = bool(signals.get("explicit_blank_notice", False))

    visual_available = bool(signals.get("visual_signals_available", False))
    image_count = int(signals.get("image_object_count") or 0)
    path_count = int(signals.get("path_object_count") or 0)
    form_count = int(signals.get("form_object_count") or 0)
    max_img_ratio = float(signals.get("max_image_area_ratio") or 0.0)
    total_img_ratio = float(signals.get("total_image_area_ratio") or 0.0)

    has_chart_caption = bool(signals.get("has_chart_caption_match", False))
    has_table_caption = bool(signals.get("has_table_caption_match", False))
    has_prose_chart_ref = bool(signals.get("has_prose_chart_ref", False))
    has_prose_table_ref = bool(signals.get("has_prose_table_ref", False))
    aligned_numeric_rows = int(signals.get("aligned_numeric_row_count") or 0)

    has_large_scan_image = (
        visual_available
        and image_count > 0
        and (
            max_img_ratio >= cfg.scan_image_coverage_threshold
            or total_img_ratio >= cfg.scan_image_coverage_threshold
        )
    )
    has_meaningful_image = (
        visual_available
        and image_count > 0
        and (
            max_img_ratio >= cfg.meaningful_image_coverage_threshold
            or total_img_ratio >= cfg.meaningful_image_coverage_threshold
        )
    )
    has_substantial_vectors = visual_available and path_count >= cfg.substantial_vector_path_threshold
    has_table_grid = visual_available and path_count >= cfg.table_grid_path_threshold

    if not visual_available:
        _append_unique(reason_codes, "visual_signals_unavailable")
        _append_unique(pending_checks, "inspect_visual_regions")
        _append_unique(
            uncertainty_notes,
            "Visual object signals could not be collected; visual presence is unknown.",
        )

    # 1. Determine text source separately from content type.
    if text_quality == "degraded" and not low_text_flag:
        text_source = "degraded_native_text"
        _append_unique(reason_codes, "native_text_degraded")
        _append_unique(content_candidates, "text")
        _append_unique(pending_checks, "run_ocr_and_verify_readability")
        _append_unique(
            uncertainty_notes,
            f"Native text shows degradation ({', '.join(broken_signals) or 'encoding anomalies'}); OCR verification needed.",
        )
    elif not low_text_flag and stripped_chars >= cfg.low_text_char_threshold:
        text_source = "native_text"
        _append_unique(reason_codes, "native_text_present")
        _append_unique(content_candidates, "text")
        if broken_signals:
            _append_unique(reason_codes, "minor_text_encoding_artifacts")
    elif has_large_scan_image:
        text_source = "image_only" if stripped_chars == 0 else "minimal_or_none"
        _append_unique(reason_codes, "low_text_below_threshold")
        _append_unique(reason_codes, "large_raster_image_detected")
        _append_unique(content_candidates, "scan")
        _append_unique(pending_checks, "run_ocr_and_verify_readability")
        _append_unique(pending_checks, "detect_scanned_tables_or_figures")
        _append_unique(
            uncertainty_notes,
            "Page appears image-based/scanned; OCR and layout detection must confirm text, tables, or figures.",
        )
    else:
        text_source = "minimal_or_none"
        _append_unique(reason_codes, "low_text_below_threshold")
        if stripped_chars == 0:
            _append_unique(reason_codes, "no_native_text")
        if "whitespace_only_text_objects" in broken_signals:
            _append_unique(reason_codes, "whitespace_only_text_objects")

    # 2. Blank / divider / unresolved low-text handling (only when not a clear large scan).
    if low_text_flag and not has_large_scan_image:
        has_any_visual = visual_available and (
            image_count > 0 or has_substantial_vectors or form_count > 0
        )
        if explicit_blank_notice:
            _append_unique(reason_codes, "explicit_blank_notice")
            _append_unique(content_candidates, "blank_or_divider")
            _append_unique(pending_checks, "verify_blank_or_divider")
        elif not has_any_visual:
            if visual_available:
                _append_unique(reason_codes, "no_visual_objects")
            _append_unique(content_candidates, "blank_or_divider")
            _append_unique(pending_checks, "verify_blank_or_divider")
            _append_unique(
                uncertainty_notes,
                "Low or zero native text without obvious raster/vector content; verify blank or divider before skipping.",
            )
        else:
            _append_unique(reason_codes, "low_text_with_visual_objects")
            _append_unique(content_candidates, "visual")
            _append_unique(content_candidates, "blank_or_divider")
            _append_unique(pending_checks, "inspect_visual_regions")
            _append_unique(pending_checks, "verify_blank_or_divider")
            _append_unique(
                uncertainty_notes,
                "Low native text alongside graphics; could be cover art, divider, diagram, or unextracted text.",
            )

    # 3. Chart / visual signals (can coexist with text).
    if has_chart_caption:
        _append_unique(reason_codes, "chart_caption_detected")
        _append_unique(content_candidates, "chart")
        _append_unique(pending_checks, "confirm_chart_regions")

    if has_meaningful_image and not has_large_scan_image:
        _append_unique(reason_codes, "raster_image_present")
        if "chart" not in content_candidates:
            _append_unique(content_candidates, "visual")
        _append_unique(pending_checks, "inspect_visual_regions")
    elif has_substantial_vectors and not has_table_caption:
        _append_unique(reason_codes, "substantial_vector_graphics")
        if "chart" not in content_candidates:
            _append_unique(content_candidates, "visual")
        _append_unique(pending_checks, "inspect_visual_regions")

    # 4. Table signals (require structural evidence, never just an inline prose reference).
    if has_table_caption:
        _append_unique(reason_codes, "table_caption_detected")
        _append_unique(content_candidates, "table")
        _append_unique(pending_checks, "confirm_table_boundaries")

    if has_table_grid and aligned_numeric_rows >= cfg.min_aligned_numeric_rows_for_table:
        _append_unique(reason_codes, "table_grid_and_numeric_rows_detected")
        _append_unique(content_candidates, "table")
        _append_unique(pending_checks, "confirm_table_boundaries")
    elif has_table_grid and has_table_caption:
        _append_unique(reason_codes, "table_grid_paths_detected")
    elif aligned_numeric_rows >= max(cfg.min_aligned_numeric_rows_for_table + 2, 5):
        _append_unique(reason_codes, "aligned_numeric_columns_detected")
        _append_unique(content_candidates, "table")
        _append_unique(pending_checks, "confirm_table_boundaries")

    # 5. Track prose-only caption mentions without false positive table/chart promotion.
    if (
        (has_prose_chart_ref or has_prose_table_ref)
        and not has_chart_caption
        and not has_table_caption
        and "chart" not in content_candidates
        and "table" not in content_candidates
    ):
        _append_unique(reason_codes, "prose_caption_reference_only")
        _append_unique(
            uncertainty_notes,
            "Text references a chart or table in prose without a standalone caption or structural evidence.",
        )

    if not content_candidates:
        _append_unique(content_candidates, "unknown")
        _append_unique(pending_checks, "manual_content_check")

    return {
        "text_source": text_source,
        "content_candidates": content_candidates,
        "reason_codes": reason_codes,
        "pending_checks": pending_checks,
        "uncertainty_notes": uncertainty_notes,
    }


def choose_routes(
    signals: Mapping[str, Any],
    config: InspectionConfig | None = None,
    classification: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assign deterministic Phase 2 extraction routes from page signals and classification."""
    cfg = config or InspectionConfig()
    cls = dict(classification) if classification is not None else classify_content(signals, cfg)

    reason_codes = list(cls["reason_codes"])
    content_candidates = list(cls["content_candidates"])
    pending_checks = list(cls["pending_checks"])
    uncertainty_notes = list(cls["uncertainty_notes"])
    text_source = str(cls["text_source"])

    if signals.get("status") == "failed":
        return {
            "text_source": text_source,
            "content_candidates": content_candidates,
            "routes": ["review"],
            "route_reasons": {
                "review": ["page_inspection_failed"],
            },
            "reason_codes": reason_codes,
            "pending_checks": pending_checks,
            "uncertainty_notes": uncertainty_notes,
        }

    route_reasons: dict[str, list[str]] = {}

    def add_route(route: str, reason: str) -> None:
        reasons = route_reasons.setdefault(route, [])
        _append_unique(reasons, reason)

    # Baseline rule: every successfully inspected page goes to layout detection in Phase 2.
    add_route("layout", "baseline_layout_detection")

    if text_source == "native_text":
        add_route("native_text", "native_text_present")
    elif text_source == "degraded_native_text":
        add_route("native_text", "native_text_degraded_partial")
        add_route("ocr", "native_text_degraded")
        add_route("review", "native_text_degraded")

    if "scan" in content_candidates:
        add_route("ocr", "large_raster_image_detected")

    if "table" in content_candidates:
        add_route("table", "table_candidate_detected")

    if "chart" in content_candidates or "visual" in content_candidates:
        visual_reason = (
            "chart_caption_detected"
            if "chart" in content_candidates
            else "visual_objects_present"
        )
        add_route("visual", visual_reason)

    if "blank_or_divider" in content_candidates:
        add_route("review", "low_text_blank_or_divider_check")

    if not bool(signals.get("visual_signals_available", False)):
        add_route("review", "visual_signals_unavailable")

    if "unknown" in content_candidates:
        add_route("review", "unresolved_content_signals")

    ordered_routes = [route for route in ROUTE_ORDER if route in route_reasons]
    if not ordered_routes:
        ordered_routes = ["layout", "review"]
        add_route("review", "fallback_review_route")

    return {
        "text_source": text_source,
        "content_candidates": content_candidates,
        "routes": ordered_routes,
        "route_reasons": route_reasons,
        "reason_codes": reason_codes,
        "pending_checks": pending_checks,
        "uncertainty_notes": uncertainty_notes,
    }
