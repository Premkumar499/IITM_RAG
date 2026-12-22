"""Canonical top-left PDF point geometry, inverse crop/deskew transforms, and IoU helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any

Box = tuple[float, float, float, float]
Point = tuple[float, float]
Polygon = list[Point]


@dataclass(frozen=True)
class RenderTransform:
    """Exact invertible mapping between rendered/cropped pixels and top-left PDF points."""

    page_width_pt: float
    page_height_pt: float
    rotation_deg: int
    dpi: int
    image_width_px: int
    image_height_px: int
    crop_offset_px: tuple[float, float] = (0.0, 0.0)
    padding_px: float = 0.0
    deskew_angle_deg: float = 0.0
    deskew_center_px: tuple[float, float] | None = None

    @property
    def scale_x(self) -> float:
        return self.image_width_px / self.page_width_pt

    @property
    def scale_y(self) -> float:
        return self.image_height_px / self.page_height_pt

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_width_pt": self.page_width_pt,
            "page_height_pt": self.page_height_pt,
            "rotation_deg": self.rotation_deg,
            "dpi": self.dpi,
            "image_width_px": self.image_width_px,
            "image_height_px": self.image_height_px,
            "crop_offset_px": list(self.crop_offset_px),
            "padding_px": self.padding_px,
            "deskew_angle_deg": self.deskew_angle_deg,
            "deskew_center_px": list(self.deskew_center_px) if self.deskew_center_px else None,
        }


def validate_page_box(box: Box, width: float, height: float) -> Box:
    """Validate a top-left PDF box without silently changing its location."""
    x0, y0, x1, y1 = box
    if not all(isfinite(v) for v in (*box, width, height)):
        raise ValueError("Coordinates and page dimensions must be finite")
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(
            f"Bounding box {box} is empty or outside the page ({width}x{height})"
        )
    return box


def _inverse_deskew_point(
    x_px: float,
    y_px: float,
    angle_deg: float,
    center_px: tuple[float, float] | None,
) -> Point:
    """Undo clockwise/CCW deskew rotation around deskew_center_px."""
    if abs(angle_deg) < 1e-9 or center_px is None:
        return (x_px, y_px)
    cx, cy = center_px
    # Forward deskew rotates image by +angle_deg; inverse rotates by -angle_deg.
    rad = math.radians(-angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    dx = x_px - cx
    dy = y_px - cy
    return (cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a)


def _forward_deskew_point(
    x_px: float,
    y_px: float,
    angle_deg: float,
    center_px: tuple[float, float] | None,
) -> Point:
    if abs(angle_deg) < 1e-9 or center_px is None:
        return (x_px, y_px)
    cx, cy = center_px
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    dx = x_px - cx
    dy = y_px - cy
    return (cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a)


def map_point_to_page(point_px: Point, transform: RenderTransform) -> Point:
    """Convert a pixel coordinate in a (possibly cropped/deskewed) image to top-left PDF points."""
    x_px, y_px = float(point_px[0]), float(point_px[1])
    if not (isfinite(x_px) and isfinite(y_px)):
        raise ValueError(f"Non-finite pixel point: {point_px!r}")

    # 1. Undo deskew rotation in crop/page pixel frame.
    ux, uy = _inverse_deskew_point(
        x_px, y_px, transform.deskew_angle_deg, transform.deskew_center_px
    )
    # 2. Shift back from crop-local pixels into full-page rendered pixel coordinates.
    full_x_px = ux + transform.crop_offset_px[0]
    full_y_px = uy + transform.crop_offset_px[1]
    # 3. Scale from rendered pixels back to PDF points (top-left origin).
    return (full_x_px / transform.scale_x, full_y_px / transform.scale_y)


def map_point_to_image(point_pt: Point, transform: RenderTransform) -> Point:
    """Forward-map top-left PDF points into the (possibly cropped/deskewed) image pixel space."""
    x_pt, y_pt = float(point_pt[0]), float(point_pt[1])
    full_x_px = x_pt * transform.scale_x
    full_y_px = y_pt * transform.scale_y
    local_x = full_x_px - transform.crop_offset_px[0]
    local_y = full_y_px - transform.crop_offset_px[1]
    return _forward_deskew_point(
        local_x, local_y, transform.deskew_angle_deg, transform.deskew_center_px
    )


def map_polygon_to_page(points_px: Sequence[Point], transform: RenderTransform) -> Polygon:
    """Transform all polygon vertices from image pixel coordinates to top-left PDF points."""
    return [map_point_to_page(pt, transform) for pt in points_px]


def polygon_bounds(polygon: Sequence[Point]) -> Box:
    """Return axis-aligned bounding box (x0, y0, x1, y1) enclosing all polygon points."""
    if not polygon:
        raise ValueError("Polygon cannot be empty")
    xs = [pt[0] for pt in polygon]
    ys = [pt[1] for pt in polygon]
    return (min(xs), min(ys), max(xs), max(ys))


def map_box_to_page(
    box_px: Box,
    transform: RenderTransform,
    round_decimals: int | None = 3,
) -> Box:
    """Map an image-space bounding box through all 4 corners back to top-left PDF points.

    Transforming all 4 corners preserves exact bounds even when deskew rotation is non-zero.
    """
    x0, y0, x1, y1 = (float(v) for v in box_px)
    if not all(isfinite(v) for v in (x0, y0, x1, y1)):
        raise ValueError(f"Non-finite pixel box: {box_px!r}")
    corners_px: list[Point] = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    corners_pt = map_polygon_to_page(corners_px, transform)
    bx0, by0, bx1, by1 = polygon_bounds(corners_pt)
    if round_decimals is not None:
        return (
            round(bx0, round_decimals),
            round(by0, round_decimals),
            round(bx1, round_decimals),
            round(by1, round_decimals),
        )
    return (bx0, by0, bx1, by1)


def page_box_to_image_px(box_pt: Box, transform: RenderTransform) -> Box:
    """Map top-left PDF points to image pixel coordinates via all 4 corners."""
    x0, y0, x1, y1 = box_pt
    corners_pt = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    corners_px = [map_point_to_image(pt, transform) for pt in corners_pt]
    return polygon_bounds(corners_px)


def compute_crop_box_px(
    box_pt: Box,
    transform: RenderTransform,
    padding_pt: float = 0.0,
) -> tuple[int, int, int, int]:
    """Compute integer pixel crop bounds clipped to the rendered page image dimensions."""
    x0 = max(0.0, box_pt[0] - padding_pt)
    y0 = max(0.0, box_pt[1] - padding_pt)
    x1 = min(transform.page_width_pt, box_pt[2] + padding_pt)
    y1 = min(transform.page_height_pt, box_pt[3] + padding_pt)

    px0 = max(0, int(math.floor(x0 * transform.scale_x)))
    py0 = max(0, int(math.floor(y0 * transform.scale_y)))
    px1 = min(transform.image_width_px, int(math.ceil(x1 * transform.scale_x)))
    py1 = min(transform.image_height_px, int(math.ceil(y1 * transform.scale_y)))
    if px1 <= px0 or py1 <= py0:
        raise ValueError(f"Empty pixel crop box computed for {box_pt}")
    return (px0, py0, px1, py1)


def pdfium_bounds_to_top_left(
    bounds: Box,
    mediabox: Box,
    rotation_deg: int,
) -> Box:
    """Convert PDFium bottom-left MediaBox coordinates to displayed top-left PDF points."""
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

    return (min(xs), min(ys), max(xs), max(ys))


def compute_iou(box_a: Box, box_b: Box) -> float:
    """Compute intersection over union for two axis-aligned boxes."""
    ix0 = max(box_a[0], box_b[0])
    iy0 = max(box_a[1], box_b[1])
    ix1 = min(box_a[2], box_b[2])
    iy1 = min(box_a[3], box_b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(0.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(0.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def suppress_duplicate_boxes(
    regions: Sequence[dict[str, Any]],
    iou_threshold: float = 0.85,
) -> list[dict[str, Any]]:
    """Suppress near-duplicate same-class detector boxes while preserving nested child regions."""
    sorted_regions = sorted(
        regions,
        key=lambda r: float(r.get("score") if r.get("score") is not None else 1.0),
        reverse=True,
    )
    kept: list[dict[str, Any]] = []
    for candidate in sorted_regions:
        cand_label = str(candidate.get("label") or "")
        cand_bbox = tuple(float(v) for v in candidate["bbox"])
        is_duplicate = False
        for existing in kept:
            if str(existing.get("label") or "") != cand_label:
                continue
            existing_bbox = tuple(float(v) for v in existing["bbox"])
            if compute_iou(cand_bbox, existing_bbox) >= iou_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            kept.append(dict(candidate))
    kept.sort(key=lambda r: (float(r["bbox"][1]), float(r["bbox"][0])))
    return kept
