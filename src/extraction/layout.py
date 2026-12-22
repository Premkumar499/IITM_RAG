"""Stage 2.2: PDFium page rendering, layout detector adapters, and region matching."""

from __future__ import annotations

import ctypes
import logging
import os
import re
import struct
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import pypdfium2 as pdfium

from src.extraction.config import BBOX_SPACE, ExtractionConfig
from src.extraction.contracts import (
    MissingDependencyError,
    ModelUnavailableError,
    make_error_record,
)
from src.extraction.geometry import (
    Box,
    RenderTransform,
    map_box_to_page,
    suppress_duplicate_boxes,
    validate_page_box,
)

LOGGER = logging.getLogger("extraction.layout")

_CHART_CAPTION_RE = re.compile(
    r"(?:chart|figure|fig\.?|graph|map)\s+([IVXLC\d]+[\dA-Za-z.\-]*)",
    re.IGNORECASE,
)


@dataclass
class RenderedPage:
    """In-memory rendered page image plus exact invertible coordinate transform."""

    document_id: str
    pdf_page: int
    page_index: int
    image: Any
    transform: RenderTransform
    mode: str = "RGB"

    def close(self) -> None:
        """Release image buffer resources promptly."""
        if hasattr(self.image, "close"):
            try:
                self.image.close()
            except Exception:
                pass
        self.image = None


class LayoutDetectorAdapter(Protocol):
    """Protocol isolating layout detection models (Docling Heron ONNX or PP-StructureV3)."""

    model_name: str
    model_version: str
    device: str

    def detect(self, image: Any, page_meta: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Return region dicts with `label`, `bbox` (image pixels), optional `polygon`/`score`."""
        ...

    def unload(self) -> None:
        """Release model memory if loaded."""
        ...


class DoclingHeronOnnxAdapter:
    """Adapter for Docling Layout Heron ONNX detector (never silently downloads or swaps)."""

    def __init__(self, device: str = "cpu", model_path: Path | None = None) -> None:
        self.model_name = "docling_heron_onnx"
        self.model_version = "configured"
        self.device = device
        self.model_path = model_path
        self._predictor: Any = None

    def _ensure_loaded(self) -> None:
        if self._predictor is not None:
            return
        try:
            import onnxruntime  # noqa: F401
        except ImportError as exc:
            raise MissingDependencyError(
                "onnxruntime is required for docling_heron_onnx layout detection."
            ) from exc

        predictor_cls = None
        for mod_name in (
            "docling_onnx_models.layoutmodel.layout_predictor",
            "docling_ibm_models.layoutmodel.layout_predictor",
        ):
            try:
                mod = __import__(mod_name, fromlist=["LayoutPredictor"])
                predictor_cls = getattr(mod, "LayoutPredictor")
                break
            except ImportError:
                continue

        if predictor_cls is None:
            raise MissingDependencyError(
                "Neither docling-onnx-models nor docling-ibm-models is installed; cannot load docling_heron_onnx."
            )

        resolved_path = self.model_path
        if resolved_path is None and os.environ.get("DOCLING_HERON_MODEL_DIR"):
            resolved_path = Path(os.environ["DOCLING_HERON_MODEL_DIR"])

        if resolved_path is None:
            raise ModelUnavailableError(
                "Heron ONNX model directory is not configured (--layout-model-dir or DOCLING_HERON_MODEL_DIR); refusing implicit model download."
            )
        if not resolved_path.exists():
            raise ModelUnavailableError(
                f"Configured Heron ONNX model path not found: {resolved_path}"
            )
        try:
            self._predictor = predictor_cls(artifact_path=str(resolved_path), device=self.device)
        except Exception as exc:
            raise ModelUnavailableError(
                f"Failed loading docling_heron_onnx ({type(exc).__name__}: {exc})"
            ) from exc

    def detect(self, image: Any, page_meta: Mapping[str, Any]) -> list[dict[str, Any]]:
        del page_meta
        self._ensure_loaded()
        if hasattr(self._predictor, "predict_batch"):
            batch = self._predictor.predict_batch([image])
            predictions = list(batch[0]) if batch else []
        else:
            predictions = list(self._predictor.predict(image))

        regions: list[dict[str, Any]] = []
        for pred in predictions:
            if isinstance(pred, Mapping):
                label = str(pred.get("label", "unknown")).lower()
                box = [float(pred["l"]), float(pred["t"]), float(pred["r"]), float(pred["b"])]
                conf = float(pred["confidence"]) if "confidence" in pred and pred["confidence"] is not None else None
            else:
                label = str(getattr(pred, "label", "unknown")).lower()
                bbox_obj = getattr(pred, "bounding_box", None)
                if bbox_obj is not None:
                    box = [float(bbox_obj.l), float(bbox_obj.t), float(bbox_obj.r), float(bbox_obj.b)]
                else:
                    box = [float(getattr(pred, "l")), float(getattr(pred, "t")), float(getattr(pred, "r")), float(getattr(pred, "b"))]
                raw_conf = getattr(pred, "confidence", None)
                conf = float(raw_conf) if raw_conf is not None else None
            regions.append({"label": label, "bbox": box, "score": conf})
        return regions

    def unload(self) -> None:
        self._predictor = None


class PPStructureLayoutAdapter:
    """Adapter for existing PP-StructureV3 layout detection path."""

    def __init__(self, device: str = "cpu") -> None:
        self.model_name = "pp_structure_v3"
        self.model_version = "configured"
        self.device = device
        self._engine: Any = None

    def _ensure_loaded(self) -> None:
        if self._engine is not None:
            return
        try:
            from paddleocr import PPStructureV3
        except ImportError as exc:
            raise MissingDependencyError(
                "paddleocr (PPStructureV3) is not installed; cannot load pp_structure_v3."
            ) from exc
        try:
            self._engine = PPStructureV3(device=self.device)
        except Exception as exc:
            raise ModelUnavailableError(
                f"Failed initializing PPStructureV3 ({type(exc).__name__}: {exc})"
            ) from exc

    def detect(self, image: Any, page_meta: Mapping[str, Any]) -> list[dict[str, Any]]:
        del page_meta
        self._ensure_loaded()
        import numpy as np

        img_input = np.asarray(image.convert("RGB")) if hasattr(image, "convert") else np.asarray(image)
        results = self._engine.predict(img_input)
        regions: list[dict[str, Any]] = []
        for item in results or []:
            data = item.json if hasattr(item, "json") else item
            if isinstance(data, Mapping) and "res" in data:
                data = data["res"]
            if isinstance(data, Mapping) and "layout_det_res" in data:
                boxes = (data["layout_det_res"] or {}).get("boxes") or []
                for b in boxes:
                    coord = b.get("coordinate") or b.get("bbox")
                    if coord and len(coord) == 4:
                        regions.append(
                            {
                                "label": str(b.get("label") or "unknown").lower(),
                                "bbox": [float(v) for v in coord],
                                "score": float(b["score"]) if b.get("score") is not None else None,
                            }
                        )
                continue
            bbox = data.get("bbox") or data.get("block_bbox") if isinstance(data, Mapping) else None
            if not bbox or len(bbox) != 4:
                continue
            regions.append(
                {
                    "label": str(data.get("label") or data.get("block_label") or "unknown").lower(),
                    "bbox": [float(v) for v in bbox],
                    "score": float(data["score"]) if data.get("score") is not None else None,
                }
            )
        return regions

    def unload(self) -> None:
        self._engine = None


def build_layout_detector(config: ExtractionConfig) -> LayoutDetectorAdapter:
    """Construct the single configured primary layout detector."""
    if config.layout_backend == "docling_heron_onnx":
        return DoclingHeronOnnxAdapter(device=config.device, model_path=config.layout_model_dir)
    if config.layout_backend == "pp_structure_v3":
        paddle_dev = "gpu" if config.device == "cuda" else config.device
        return PPStructureLayoutAdapter(device=paddle_dev)
    raise ValueError(f"Unsupported layout_backend: {config.layout_backend}")


class _StdlibRgbImage:
    """Minimal PIL-compatible RGB image fallback when Pillow is not installed."""

    mode = "RGB"

    def __init__(self, width: int, height: int, rgb_bytes: bytes) -> None:
        self.size = (width, height)
        self._data = rgb_bytes

    def crop(self, box: tuple[int, int, int, int]) -> "_StdlibRgbImage":
        x0, y0, x1, y1 = box
        w, _ = self.size
        row_bytes = (x1 - x0) * 3
        chunks = [
            self._data[(y * w + x0) * 3 : (y * w + x0) * 3 + row_bytes]
            for y in range(y0, y1)
        ]
        return _StdlibRgbImage(x1 - x0, y1 - y0, b"".join(chunks))

    def save(self, path: Path) -> None:
        w, h = self.size
        raw_rows = b"".join(
            b"\x00" + self._data[y * w * 3 : (y + 1) * w * 3] for y in range(h)
        )

        def chunk(tag: bytes, payload: bytes) -> bytes:
            crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
            return struct.pack("!I", len(payload)) + tag + payload + struct.pack("!I", crc)

        ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
        png = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw_rows, level=1))
            + chunk(b"IEND", b"")
        )
        Path(path).write_bytes(png)

    def close(self) -> None:
        self._data = b""


def _bitmap_to_image(bitmap: Any) -> Any:
    try:
        return bitmap.to_pil()
    except ImportError:
        w = int(bitmap.width)
        h = int(bitmap.height)
        stride = int(bitmap.stride)
        raw = ctypes.string_at(bitmap.buffer, stride * h)
        # PDFium renders BGR/BGRx; convert to tightly packed RGB bytes.
        bpp = max(3, stride // max(w, 1))
        rgb = bytearray(w * h * 3)
        dst = 0
        for y in range(h):
            row_start = y * stride
            for x in range(w):
                px = row_start + x * bpp
                rgb[dst] = raw[px + 2]
                rgb[dst + 1] = raw[px + 1]
                rgb[dst + 2] = raw[px]
                dst += 3
        return _StdlibRgbImage(w, h, bytes(rgb))


def render_page(
    pdf_path: Path,
    page_index: int,
    dpi: int,
    document_id: str = "",
) -> RenderedPage:
    """Render one PDF page at `dpi` via PDFium and preserve exact pixel<->point transform."""
    scale = dpi / 72.0
    doc: pdfium.PdfDocument | None = None
    page: pdfium.PdfPage | None = None
    bitmap: Any = None
    try:
        doc = pdfium.PdfDocument(Path(pdf_path))
        page = doc[page_index]
        width_pt, height_pt = (float(v) for v in page.get_size())
        rotation_deg = int(page.get_rotation())
        bitmap = page.render(scale=scale)
        pil_image = _bitmap_to_image(bitmap)
        img_w, img_h = pil_image.size
        transform = RenderTransform(
            page_width_pt=width_pt,
            page_height_pt=height_pt,
            rotation_deg=rotation_deg,
            dpi=dpi,
            image_width_px=int(img_w),
            image_height_px=int(img_h),
        )
        return RenderedPage(
            document_id=document_id,
            pdf_page=page_index + 1,
            page_index=page_index,
            image=pil_image,
            transform=transform,
            mode=str(getattr(pil_image, "mode", "RGB")),
        )
    finally:
        if bitmap is not None and hasattr(bitmap, "close"):
            try:
                bitmap.close()
            except Exception:
                pass
        if page is not None:
            page.close()
        if doc is not None:
            doc.close()


def _normalize_region_label(
    raw_label: str,
    page_record: Mapping[str, Any],
) -> str:
    label = raw_label.strip().lower().replace(" ", "_")
    if label in {"chart", "figure", "picture"}:
        # A picture detection alone does not prove it is a chart unless hints/captions support it.
        if label == "chart":
            return "chart"
        if page_record.get("chart_captions"):
            return "picture"
        return "picture"
    if label in {"table", "tab"}:
        return "table"
    if label in {"caption", "title", "section_header", "text", "list_item", "footnote", "page_header", "page_footer"}:
        return label
    return label or "unknown"


def _attach_caption_hints(
    regions: list[dict[str, Any]],
    page_record: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Pair nearby captions or Phase 1 chart captions without merging distinct figures."""
    chart_captions = list(page_record.get("chart_captions") or [])
    table_captions = list(page_record.get("table_captions") or [])
    caption_regions = [r for r in regions if r["label"] == "caption"]

    for region in regions:
        if region["label"] not in {"picture", "chart", "table"}:
            continue
        rx0, ry0, rx1, ry1 = region["bbox"]
        nearest_caption: str | None = None
        best_dist = float("inf")
        for cap in caption_regions:
            cx0, cy0, cx1, cy1 = cap["bbox"]
            # Check horizontal overlap and vertical proximity (above or below region).
            horiz_overlap = min(rx1, cx1) - max(rx0, cx0) > 0
            if not horiz_overlap:
                continue
            v_dist = min(abs(ry0 - cy1), abs(cy0 - ry1))
            if v_dist < 60.0 and v_dist < best_dist:
                best_dist = v_dist
                nearest_caption = cap.get("text_hint")

        if nearest_caption:
            region["caption"] = nearest_caption
            if region["label"] == "picture" and _CHART_CAPTION_RE.search(nearest_caption):
                region["label"] = "chart"
                match = _CHART_CAPTION_RE.search(nearest_caption)
                if match:
                    region["identifier"] = match.group(1)
        elif region["label"] == "picture" and len(chart_captions) == 1:
            # Only auto-tag when unambiguous or wait for caption matching in Stage 2.5.
            region["candidate_captions"] = chart_captions
        elif region["label"] == "picture" and len(chart_captions) > 1:
            region["candidate_captions"] = chart_captions
        if region["label"] == "table" and table_captions:
            region["candidate_captions"] = table_captions

    return regions


def detect_regions(
    rendered: RenderedPage,
    page_record: Mapping[str, Any],
    detector: LayoutDetectorAdapter,
    config: ExtractionConfig,
    run_id: str = "",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run layout detection, invert transforms to PDF points, validate boxes, and suppress duplicates."""
    raw_predictions = detector.detect(rendered.image, page_record)
    transform = rendered.transform
    validated_regions: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for idx, pred in enumerate(raw_predictions):
        raw_bbox = pred.get("bbox")
        raw_label = str(pred.get("label") or "unknown")
        if not raw_bbox or len(raw_bbox) != 4:
            errors.append(
                make_error_record(
                    run_id=run_id,
                    document_id=str(page_record["document_id"]),
                    pdf_page=int(page_record["pdf_page"]),
                    region_id=f"raw_{idx:02d}",
                    stage="layout_detection",
                    error_type="InvalidRawBox",
                    message=f"Detector returned malformed bbox: {raw_bbox!r}",
                    context={"raw_label": raw_label},
                )
            )
            continue

        try:
            px_box: Box = (
                float(raw_bbox[0]),
                float(raw_bbox[1]),
                float(raw_bbox[2]),
                float(raw_bbox[3]),
            )
            page_box = map_box_to_page(px_box, transform)
            validate_page_box(page_box, transform.page_width_pt, transform.page_height_pt)
        except Exception as exc:
            errors.append(
                make_error_record(
                    run_id=run_id,
                    document_id=str(page_record["document_id"]),
                    pdf_page=int(page_record["pdf_page"]),
                    region_id=f"raw_{idx:02d}",
                    stage="geometry_validation",
                    error_type=type(exc).__name__,
                    message=str(exc),
                    context={
                        "raw_bbox_px": list(raw_bbox),
                        "transform": transform.to_dict(),
                        "raw_label": raw_label,
                    },
                )
            )
            continue

        norm_label = _normalize_region_label(raw_label, page_record)
        validated_regions.append(
            {
                "label": norm_label,
                "raw_label": raw_label,
                "bbox": list(page_box),
                "bbox_space": BBOX_SPACE,
                "score": float(pred["score"]) if pred.get("score") is not None else None,
                "text_hint": pred.get("text_hint"),
                "detector": getattr(detector, "model_name", config.layout_backend),
            }
        )

    deduped = suppress_duplicate_boxes(
        validated_regions, iou_threshold=config.duplicate_iou_threshold
    )
    paired = _attach_caption_hints(deduped, page_record)

    final_regions: list[dict[str, Any]] = []
    for idx, region in enumerate(paired, start=1):
        region["region_id"] = f"r{idx:02d}"
        final_regions.append(region)

    return final_regions, errors
