"""Unit tests for pure classification and Phase 2 routing rules."""

from __future__ import annotations

from src.inspection.config import InspectionConfig
from src.inspection.routing import choose_routes, classify_content


def _base_signals(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "status": "inspected",
        "stripped_char_count": 1200,
        "low_text_flag": False,
        "text_quality": "usable",
        "broken_text_signals": [],
        "explicit_blank_notice": False,
        "visual_signals_available": True,
        "image_object_count": 0,
        "path_object_count": 2,
        "form_object_count": 0,
        "max_image_area_ratio": 0.0,
        "total_image_area_ratio": 0.0,
        "has_chart_caption_match": False,
        "has_table_caption_match": False,
        "has_prose_chart_ref": False,
        "has_prose_table_ref": False,
        "aligned_numeric_row_count": 0,
    }
    base.update(overrides)
    return base


def test_normal_digital_text_routing() -> None:
    signals = _base_signals()
    res = choose_routes(signals, InspectionConfig())
    assert res["text_source"] == "native_text"
    assert res["content_candidates"] == ["text"]
    assert res["routes"] == ["native_text", "layout"]
    assert res["pending_checks"] == []


def test_image_only_scan_routing() -> None:
    signals = _base_signals(
        stripped_char_count=0,
        low_text_flag=True,
        text_quality="empty",
        image_object_count=1,
        path_object_count=0,
        max_image_area_ratio=0.98,
        total_image_area_ratio=0.98,
    )
    res = choose_routes(signals, InspectionConfig())
    assert res["text_source"] == "image_only"
    assert "scan" in res["content_candidates"]
    assert res["routes"] == ["layout", "ocr"]
    assert "run_ocr_and_verify_readability" in res["pending_checks"]


def test_mixed_chart_page_routing() -> None:
    signals = _base_signals(
        image_object_count=2,
        path_object_count=24,
        max_image_area_ratio=0.16,
        total_image_area_ratio=0.32,
        has_chart_caption_match=True,
    )
    res = choose_routes(signals, InspectionConfig())
    assert res["text_source"] == "native_text"
    assert res["content_candidates"] == ["text", "chart"]
    assert res["routes"] == ["native_text", "layout", "visual"]
    assert "confirm_chart_regions" in res["pending_checks"]


def test_digital_table_page_routing() -> None:
    signals = _base_signals(
        path_object_count=157,
        has_table_caption_match=True,
        aligned_numeric_row_count=4,
    )
    res = choose_routes(signals, InspectionConfig())
    assert res["text_source"] == "native_text"
    assert "table" in res["content_candidates"]
    assert res["routes"] == ["native_text", "layout", "table"]
    assert "confirm_table_boundaries" in res["pending_checks"]


def test_scanned_table_defers_table_route_until_ocr() -> None:
    # Image-only scan with table content cannot be confirmed as table from native text yet.
    signals = _base_signals(
        stripped_char_count=0,
        low_text_flag=True,
        text_quality="empty",
        image_object_count=1,
        max_image_area_ratio=1.0,
        total_image_area_ratio=1.0,
    )
    res = choose_routes(signals, InspectionConfig())
    assert "ocr" in res["routes"]
    assert "layout" in res["routes"]
    assert "table" not in res["routes"]
    assert "detect_scanned_tables_or_figures" in res["pending_checks"]


def test_blank_page_routing() -> None:
    signals = _base_signals(
        stripped_char_count=29,
        low_text_flag=True,
        text_quality="minimal",
        explicit_blank_notice=True,
        path_object_count=0,
    )
    res = choose_routes(signals, InspectionConfig())
    assert res["text_source"] == "minimal_or_none"
    assert res["content_candidates"] == ["blank_or_divider"]
    assert res["routes"] == ["layout", "review"]
    assert "verify_blank_or_divider" in res["pending_checks"]


def test_misleading_prose_caption_does_not_trigger_table_or_visual() -> None:
    signals = _base_signals(
        has_chart_caption_match=False,
        has_table_caption_match=False,
        has_prose_chart_ref=True,
        has_prose_table_ref=True,
        image_object_count=0,
        path_object_count=2,
        aligned_numeric_row_count=0,
    )
    cls = classify_content(signals, InspectionConfig())
    res = choose_routes(signals, InspectionConfig(), classification=cls)
    assert res["content_candidates"] == ["text"]
    assert res["routes"] == ["native_text", "layout"]
    assert "prose_caption_reference_only" in res["reason_codes"]


def test_degraded_text_routes_to_native_ocr_and_review() -> None:
    signals = _base_signals(
        text_quality="degraded",
        broken_text_signals=["cid_glyph_pattern"],
    )
    res = choose_routes(signals, InspectionConfig())
    assert res["text_source"] == "degraded_native_text"
    assert set(res["routes"]) == {"native_text", "layout", "ocr", "review"}


def test_failed_page_routes_to_review_only() -> None:
    signals = {"status": "failed", "error": "PdfiumError: bad page"}
    res = choose_routes(signals, InspectionConfig())
    assert res["text_source"] == "unknown"
    assert res["routes"] == ["review"]
    assert "page_inspection_failed" in res["reason_codes"]


def test_49_vs_50_char_boundary_and_vector_only_graphics() -> None:
    cfg = InspectionConfig()
    sig_49 = _base_signals(
        stripped_char_count=49,
        low_text_flag=True,
        text_quality="minimal",
        path_object_count=1,
    )
    res_49 = choose_routes(sig_49, cfg)
    assert res_49["text_source"] == "minimal_or_none"
    assert "review" in res_49["routes"]

    sig_50 = _base_signals(
        stripped_char_count=50,
        low_text_flag=False,
        text_quality="usable",
        path_object_count=1,
    )
    res_50 = choose_routes(sig_50, cfg)
    assert res_50["text_source"] == "native_text"
    assert res_50["routes"] == ["native_text", "layout"]

    # Vector-only graphics (no text, no raster images, substantial vector paths)
    sig_vec = _base_signals(
        stripped_char_count=0,
        low_text_flag=True,
        text_quality="empty",
        image_object_count=0,
        path_object_count=40,
    )
    res_vec = choose_routes(sig_vec, cfg)
    assert "visual" in res_vec["content_candidates"]
    assert "visual" in res_vec["routes"]
    assert "review" in res_vec["routes"]
