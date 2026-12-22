"""Stage 2.3: Native PDFium text extraction and scanned OCR adapter."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import pypdfium2 as pdfium

from src.extraction.config import BBOX_SPACE, ExtractionConfig
from src.extraction.contracts import (
    MissingDependencyError,
    ModelUnavailableError,
    make_error_record,
    make_evidence_id,
    validate_evidence_record,
)
from src.extraction.geometry import (
    Box,
    RenderTransform,
    compute_crop_box_px,
    compute_iou,
    map_box_to_page,
    pdfium_bounds_to_top_left,
    validate_page_box,
)
from src.extraction.layout import RenderedPage

LOGGER = logging.getLogger("extraction.text")


class OcrAdapter(Protocol):
    """Protocol isolating OCR backends (PaddleOCR-VL-1.6-0.9B or PaddleOCR)."""

    model_name: str
    model_version: str
    device: str

    def recognize(self, image_crop: Any, region_meta: Mapping[str, Any]) -> dict[str, Any]:
        """Return `lines` (`[{text, bbox_px?, confidence?}]`) or `full_text`."""
        ...

    def unload(self) -> None:
        """Release model memory if loaded."""
        ...


class PaddleOcrVlAdapter:
    """Adapter for PaddleOCR-VL-1.6-0.9B for scans and difficult regions."""

    def __init__(self, device: str = "cpu") -> None:
        self.model_name = "paddleocr_vl_1_6"
        self.model_version = "0.9B-configured"
        self.device = device
        self._pipeline: Any = None

    def _ensure_loaded(self) -> None:
        if self._pipeline is not None:
            return
        try:
            from paddleocr import PaddleOCRVL
        except ImportError as exc:
            raise MissingDependencyError(
                "PaddleOCRVL is not installed; cannot load paddleocr_vl_1_6."
            ) from exc
        try:
            paddle_dev = "gpu" if self.device == "cuda" else self.device
            self._pipeline = PaddleOCRVL(device=paddle_dev)
        except TypeError:
            self._pipeline = PaddleOCRVL()
        except Exception as exc:
            raise ModelUnavailableError(
                f"Failed loading PaddleOCRVL ({type(exc).__name__}: {exc})"
            ) from exc

    def recognize(self, image_crop: Any, region_meta: Mapping[str, Any]) -> dict[str, Any]:
        del region_meta
        self._ensure_loaded()
        import numpy as np

        img_input = np.asarray(image_crop.convert("RGB")) if hasattr(image_crop, "convert") else np.asarray(image_crop)
        outputs = list(self._pipeline.predict(img_input) or [])
        lines: list[dict[str, Any]] = []
        for out in outputs:
            data = out.json if hasattr(out, "json") else out
            if isinstance(data, Mapping) and "res" in data:
                data = data["res"]
            if isinstance(data, Mapping):
                blocks = data.get("parsing_res_list")
                if isinstance(blocks, list):
                    for blk in blocks:
                        txt = str(blk.get("block_content") or blk.get("text") or "").strip()
                        if not txt:
                            continue
                        item: dict[str, Any] = {"text": txt}
                        bbox = blk.get("block_bbox") or blk.get("bbox")
                        if bbox and len(bbox) == 4:
                            item["bbox_px"] = [float(v) for v in bbox]
                        lines.append(item)
                    continue
                text = str(data.get("text") or data.get("rec_text") or "").strip()
                if text:
                    item = {"text": text}
                    if data.get("bbox") and len(data["bbox"]) == 4:
                        item["bbox_px"] = [float(v) for v in data["bbox"]]
                    if data.get("score") is not None:
                        item["confidence"] = float(data["score"])
                    lines.append(item)
        return {"lines": lines, "full_text": "\n".join(ln["text"] for ln in lines)}

    def unload(self) -> None:
        self._pipeline = None


class PaddleOcrStandardAdapter:
    """Adapter for CPU/GPU PaddleOCR recognition path."""

    def __init__(self, device: str = "cpu") -> None:
        self.model_name = "paddleocr"
        self.model_version = "configured"
        self.device = device
        self._ocr: Any = None

    def _ensure_loaded(self) -> None:
        if self._ocr is not None:
            return
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise MissingDependencyError(
                "paddleocr is not installed; cannot load paddleocr adapter."
            ) from exc
        try:
            self._ocr = PaddleOCR(use_angle_cls=True, lang="en")
        except Exception as exc:
            raise ModelUnavailableError(
                f"Failed loading PaddleOCR ({type(exc).__name__}: {exc})"
            ) from exc

    def recognize(self, image_crop: Any, region_meta: Mapping[str, Any]) -> dict[str, Any]:
        del region_meta
        self._ensure_loaded()
        import numpy as np

        img_input = np.asarray(image_crop.convert("RGB")) if hasattr(image_crop, "convert") else np.asarray(image_crop)
        raw = self._ocr.ocr(img_input)
        lines: list[dict[str, Any]] = []
        for block in raw or []:
            if isinstance(block, Mapping) and "rec_texts" in block:
                texts = block.get("rec_texts") or []
                scores = block.get("rec_scores") or []
                polys = block.get("rec_polys") or block.get("dt_polys") or []
                for idx, txt in enumerate(texts):
                    item: dict[str, Any] = {"text": str(txt)}
                    if idx < len(polys) and polys[idx] is not None:
                        xs = [float(pt[0]) for pt in polys[idx]]
                        ys = [float(pt[1]) for pt in polys[idx]]
                        item["bbox_px"] = [min(xs), min(ys), max(xs), max(ys)]
                    if idx < len(scores) and scores[idx] is not None:
                        item["confidence"] = float(scores[idx])
                    lines.append(item)
                continue
            for entry in block or []:
                poly, rec = entry
                text, conf = rec[0], rec[1]
                xs = [pt[0] for pt in poly]
                ys = [pt[1] for pt in poly]
                lines.append(
                    {
                        "text": str(text),
                        "bbox_px": [min(xs), min(ys), max(xs), max(ys)],
                        "confidence": float(conf) if conf is not None else None,
                    }
                )
        return {"lines": lines, "full_text": "\n".join(ln["text"] for ln in lines)}

    def unload(self) -> None:
        self._ocr = None


def build_ocr_adapter(config: ExtractionConfig) -> OcrAdapter:
    """Construct the configured OCR backend without downloading or swapping models."""
    if config.ocr_backend == "paddleocr_vl_1_6":
        return PaddleOcrVlAdapter(device=config.device)
    if config.ocr_backend == "paddleocr":
        return PaddleOcrStandardAdapter(device=config.device)
    raise ValueError(f"Unsupported ocr_backend: {config.ocr_backend}")


def _match_region_for_box(
    box: Box,
    regions: Sequence[Mapping[str, Any]],
) -> str:
    """Link an extracted text block to its best overlapping layout region, or 'page'."""
    best_region_id = "page"
    best_score = 0.0
    for region in regions:
        rb = region.get("bbox")
        if not rb or len(rb) != 4:
            continue
        rbox: Box = (float(rb[0]), float(rb[1]), float(rb[2]), float(rb[3]))
        iou = compute_iou(box, rbox)
        # Also check containment inside region
        ix0 = max(box[0], rbox[0])
        iy0 = max(box[1], rbox[1])
        ix1 = min(box[2], rbox[2])
        iy1 = min(box[3], rbox[3])
        if ix1 > ix0 and iy1 > iy0:
            inter = (ix1 - ix0) * (iy1 - iy0)
            box_area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-6)
            containment = inter / box_area
        else:
            containment = 0.0
        score = max(iou, containment * 0.9)
        if score > 0.25 and score > best_score:
            best_score = score
            best_region_id = str(region["region_id"])
    return best_region_id


def extract_native_text(
    pdf_path: Path,
    page_index: int,
    regions: Sequence[Mapping[str, Any]],
    page_meta: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract ordered native text blocks with top-left PDF point boxes via PDFium."""
    doc: pdfium.PdfDocument | None = None
    page: pdfium.PdfPage | None = None
    textpage: pdfium.PdfTextPage | None = None
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    document_id = str(page_meta["document_id"])
    filename = str(page_meta["filename"])
    pdf_page = int(page_meta["pdf_page"])
    printed_page = page_meta.get("printed_page")

    try:
        doc = pdfium.PdfDocument(Path(pdf_path))
        page = doc[page_index]
        width_pt, height_pt = (float(v) for v in page.get_size())
        rotation_deg = int(page.get_rotation())
        mediabox = tuple(float(v) for v in page.get_mediabox())

        textpage = page.get_textpage()
        rect_count = textpage.count_rects()

        raw_blocks: list[tuple[Box, str]] = []
        for i in range(rect_count):
            rect = textpage.get_rect(i)  # (left, bottom, right, top)
            text = textpage.get_text_bounded(*rect) or ""
            cleaned = " ".join(text.split())
            if not cleaned:
                continue
            top_left_box = pdfium_bounds_to_top_left(
                (float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])),
                (mediabox[0], mediabox[1], mediabox[2], mediabox[3]),
                rotation_deg,
            )
            rounded_box: Box = (
                round(top_left_box[0], 3),
                round(top_left_box[1], 3),
                round(top_left_box[2], 3),
                round(top_left_box[3], 3),
            )
            raw_blocks.append((rounded_box, text.strip()))

        # Fallback if PDFium exposes range text without bounded rects.
        if not raw_blocks:
            full_text = (textpage.get_text_range() or "").strip()
            if full_text:
                raw_blocks.append(((0.0, 0.0, round(width_pt, 3), round(height_pt, 3)), full_text))

        # Order top-to-bottom, left-to-right for reading continuity.
        raw_blocks.sort(key=lambda item: (round(item[0][1], 1), round(item[0][0], 1)))

        seen_fingerprints: set[tuple[str, str]] = set()
        for idx, (box, text) in enumerate(raw_blocks, start=1):
            region_id = _match_region_for_box(box, regions)
            dedup_key = (region_id, " ".join(text.split()))
            if dedup_key in seen_fingerprints:
                continue
            seen_fingerprints.add(dedup_key)

            try:
                validate_page_box(box, width_pt, height_pt)
                bbox_val: list[float] | None = list(box)
                precision = "word" if rect_count > 0 else "page"
            except ValueError as exc:
                bbox_val = None
                precision = "page"
                errors.append(
                    make_error_record(
                        run_id=str(page_meta.get("run_id") or ""),
                        document_id=document_id,
                        pdf_page=pdf_page,
                        region_id=region_id,
                        stage="native_text_geometry",
                        error_type="ValueError",
                        message=str(exc),
                        context={"raw_box": list(box)},
                    )
                )

            rec = validate_evidence_record(
                {
                    "evidence_id": make_evidence_id(document_id, pdf_page, region_id, f"txt{idx:03d}"),
                    "document_id": document_id,
                    "filename": filename,
                    "pdf_page": pdf_page,
                    "printed_page": printed_page,
                    "region_id": region_id,
                    "type": "text_block",
                    "raw_text": text,
                    "bbox": bbox_val,
                    "bbox_space": BBOX_SPACE,
                    "location_precision": precision,
                    "method": "native_text",
                    "verification_status": "extracted",
                },
                page_width=width_pt,
                page_height=height_pt,
            )
            records.append(rec)
    finally:
        if textpage is not None:
            textpage.close()
        if page is not None:
            page.close()
        if doc is not None:
            doc.close()

    return records, errors


def _optional_deskew_image(image: Any) -> tuple[Any, float, tuple[float, float] | None]:
    """Detect and correct skew only when OpenCV is available and skew exceeds 0.5 deg."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return image, 0.0, None

    arr = np.asarray(image)
    if arr.ndim == 3:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    else:
        gray = arr
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 50:
        return image, 0.0, None

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) < 0.5 or abs(angle) > 15.0:
        return image, 0.0, None

    h, w = arr.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        arr,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, float(angle), center


def recognize_scan(
    rendered: RenderedPage,
    regions: Sequence[Mapping[str, Any]],
    ocr_adapter: OcrAdapter,
    page_meta: Mapping[str, Any],
    crop_dir: Path,
    config: ExtractionConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run configured OCR over image-based regions (or full page) preserving inverse geometry."""
    document_id = str(page_meta["document_id"])
    filename = str(page_meta["filename"])
    pdf_page = int(page_meta["pdf_page"])
    printed_page = page_meta.get("printed_page")
    base_transform = rendered.transform

    target_regions = [
        r for r in regions if r.get("label") not in {"table", "chart", "picture"}
    ]
    if not target_regions:
        target_regions = [
            {
                "region_id": "page",
                "label": "scan_page",
                "bbox": [0.0, 0.0, base_transform.page_width_pt, base_transform.page_height_pt],
            }
        ]

    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    crop_dir.mkdir(parents=True, exist_ok=True)

    for region in target_regions:
        region_id = str(region["region_id"])
        rbox = tuple(float(v) for v in region["bbox"])
        if region_id == "page":
            crop_px = (0, 0, base_transform.image_width_px, base_transform.image_height_px)
            crop_img = rendered.image
            crop_rel = None
        else:
            crop_px = compute_crop_box_px(
                (rbox[0], rbox[1], rbox[2], rbox[3]),
                base_transform,
                padding_pt=config.crop_padding_pt,
            )
            crop_img = rendered.image.crop(crop_px)
            crop_file = crop_dir / f"{region_id}.png"
            crop_img.save(crop_file)
            crop_rel = f"pages/{document_id}/{pdf_page:04d}/{region_id}.png"

        deskewed_img, deskew_angle, deskew_center = _optional_deskew_image(crop_img)
        crop_transform = RenderTransform(
            page_width_pt=base_transform.page_width_pt,
            page_height_pt=base_transform.page_height_pt,
            rotation_deg=base_transform.rotation_deg,
            dpi=base_transform.dpi,
            image_width_px=base_transform.image_width_px,
            image_height_px=base_transform.image_height_px,
            crop_offset_px=(float(crop_px[0]), float(crop_px[1])),
            padding_px=config.crop_padding_pt * base_transform.scale_x,
            deskew_angle_deg=deskew_angle,
            deskew_center_px=deskew_center,
        )

        ocr_out = ocr_adapter.recognize(deskewed_img, {**page_meta, "region_id": region_id})
        lines = list(ocr_out.get("lines") or [])
        full_text = str(ocr_out.get("full_text") or "").strip()

        if not lines and not full_text:
            # Never emit a silent blank success for an OCR-routed region.
            rec = validate_evidence_record(
                {
                    "evidence_id": make_evidence_id(document_id, pdf_page, region_id, "ocr001"),
                    "document_id": document_id,
                    "filename": filename,
                    "pdf_page": pdf_page,
                    "printed_page": printed_page,
                    "region_id": region_id,
                    "type": "ocr_text",
                    "raw_text": None,
                    "bbox": list(rbox) if region_id != "page" else None,
                    "bbox_space": BBOX_SPACE,
                    "location_precision": "region" if region_id != "page" else "page",
                    "crop_path": crop_rel,
                    "method": getattr(ocr_adapter, "model_name", config.ocr_backend),
                    "verification_status": "needs_review",
                    "reason": "unreadable_ocr_region",
                },
                page_width=base_transform.page_width_pt,
                page_height=base_transform.page_height_pt,
            )
            records.append(rec)
            continue

        if not lines and full_text:
            lines = [{"text": full_text}]

        for line_idx, line in enumerate(lines, start=1):
            text = str(line.get("text") or "").strip()
            if not text:
                continue
            bbox_val: list[float] | None = list(rbox) if region_id != "page" else None
            precision = "region" if region_id != "page" else "page"
            if line.get("bbox_px") and len(line["bbox_px"]) == 4:
                px_line = tuple(float(v) for v in line["bbox_px"])
                try:
                    mapped = map_box_to_page(
                        (px_line[0], px_line[1], px_line[2], px_line[3]),
                        crop_transform,
                    )
                    validate_page_box(
                        mapped, base_transform.page_width_pt, base_transform.page_height_pt
                    )
                    bbox_val = list(mapped)
                    precision = "word"
                except ValueError as exc:
                    errors.append(
                        make_error_record(
                            run_id=str(page_meta.get("run_id") or ""),
                            document_id=document_id,
                            pdf_page=pdf_page,
                            region_id=region_id,
                            stage="ocr_geometry",
                            error_type="ValueError",
                            message=str(exc),
                            context={"raw_bbox_px": list(px_line), "transform": crop_transform.to_dict()},
                        )
                    )

            rec_payload: dict[str, Any] = {
                "evidence_id": make_evidence_id(
                    document_id, pdf_page, region_id, f"ocr{line_idx:03d}"
                ),
                "document_id": document_id,
                "filename": filename,
                "pdf_page": pdf_page,
                "printed_page": printed_page,
                "region_id": region_id,
                "type": "ocr_text",
                "raw_text": text,
                "bbox": bbox_val,
                "bbox_space": BBOX_SPACE,
                "location_precision": precision,
                "crop_path": crop_rel,
                "method": getattr(ocr_adapter, "model_name", config.ocr_backend),
                "verification_status": "extracted",
            }
            if line.get("confidence") is not None:
                rec_payload["ocr_confidence"] = float(line["confidence"])
            records.append(
                validate_evidence_record(
                    rec_payload,
                    page_width=base_transform.page_width_pt,
                    page_height=base_transform.page_height_pt,
                )
            )

    return records, errors
