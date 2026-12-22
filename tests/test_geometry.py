"""Unit tests for canonical geometry, inverse crop/deskew transforms, and box validation."""

from __future__ import annotations

import math

import pytest

from src.extraction.geometry import (
    RenderTransform,
    compute_crop_box_px,
    compute_iou,
    map_box_to_page,
    page_box_to_image_px,
    pdfium_bounds_to_top_left,
    suppress_duplicate_boxes,
    validate_page_box,
)


def test_validate_page_box_rejects_invalid_and_out_of_bounds() -> None:
    assert validate_page_box((10.0, 20.0, 100.0, 200.0), 595.0, 842.0) == (10.0, 20.0, 100.0, 200.0)
    with pytest.raises(ValueError):
        validate_page_box((100.0, 20.0, 100.0, 200.0), 595.0, 842.0)
    with pytest.raises(ValueError):
        validate_page_box((-1.0, 20.0, 100.0, 200.0), 595.0, 842.0)
    with pytest.raises(ValueError):
        validate_page_box((10.0, 20.0, 600.0, 200.0), 595.0, 842.0)
    with pytest.raises(ValueError):
        validate_page_box((math.nan, 20.0, 100.0, 200.0), 595.0, 842.0)


@pytest.mark.parametrize(
    ("dpi", "crop_offset", "deskew_deg"),
    [
        (150, (0.0, 0.0), 0.0),
        (300, (120.0, 240.0), 0.0),
        (300, (80.0, 150.0), 3.5),
    ],
)
def test_coordinate_round_trip_within_one_rendered_pixel(
    dpi: int,
    crop_offset: tuple[float, float],
    deskew_deg: float,
) -> None:
    scale = dpi / 72.0
    width_pt, height_pt = 576.0, 792.0
    img_w = int(round(width_pt * scale))
    img_h = int(round(height_pt * scale))
    transform = RenderTransform(
        page_width_pt=width_pt,
        page_height_pt=height_pt,
        rotation_deg=0,
        dpi=dpi,
        image_width_px=img_w,
        image_height_px=img_h,
        crop_offset_px=crop_offset,
        deskew_angle_deg=deskew_deg,
        deskew_center_px=(400.0, 300.0) if deskew_deg else None,
    )
    original_pt = (72.0, 120.0, 480.0, 340.0)
    px_box = page_box_to_image_px(original_pt, transform)
    recovered_pt = map_box_to_page(px_box, transform, round_decimals=None)

    # Without deskew, axis-aligned round-trip error must be < 1 rendered pixel.
    if deskew_deg == 0.0:
        for orig, rec in zip(original_pt, recovered_pt):
            assert abs(orig - rec) * scale < 1.0
    else:
        # With rotated corners, recovered AABB encloses the original box accurately.
        assert recovered_pt[0] <= original_pt[0] + 1.0
        assert recovered_pt[1] <= original_pt[1] + 1.0
        assert recovered_pt[2] >= original_pt[2] - 1.0
        assert recovered_pt[3] >= original_pt[3] - 1.0


def test_compute_crop_box_px_and_pdfium_rotation() -> None:
    transform = RenderTransform(
        page_width_pt=595.0,
        page_height_pt=842.0,
        rotation_deg=0,
        dpi=144,
        image_width_px=1190,
        image_height_px=1684,
    )
    crop = compute_crop_box_px((50.0, 100.0, 200.0, 300.0), transform, padding_pt=10.0)
    assert crop == (80, 180, 420, 620)

    # 270-degree rotated landscape page -> top-left displayed coordinates remain non-negative.
    tl = pdfium_bounds_to_top_left(
        (100.0, 50.0, 300.0, 250.0),
        (0.0, 0.0, 842.0, 595.0),
        rotation_deg=270,
    )
    assert tl[0] < tl[2] and tl[1] < tl[3]
    assert 0 <= tl[0] and tl[2] <= 595.0
    assert 0 <= tl[1] and tl[3] <= 842.0


def test_suppress_duplicate_boxes_keeps_nested_different_classes() -> None:
    regions = [
        {"label": "table", "bbox": [50.0, 100.0, 500.0, 400.0], "score": 0.95},
        {"label": "table", "bbox": [52.0, 102.0, 498.0, 398.0], "score": 0.80},
        {"label": "table_cell", "bbox": [60.0, 120.0, 150.0, 150.0], "score": 0.90},
    ]
    kept = suppress_duplicate_boxes(regions, iou_threshold=0.85)
    assert len(kept) == 2
    assert {r["label"] for r in kept} == {"table", "table_cell"}
    assert compute_iou((0.0, 0.0, 10.0, 10.0), (5.0, 5.0, 15.0, 15.0)) == pytest.approx(25.0 / 175.0)
