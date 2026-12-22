"""Stage 2.5: Chart/map cropping, chart recognition adapters, and optional VLM fallback."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from src.extraction.config import BBOX_SPACE, ExtractionConfig
from src.extraction.contracts import (
    VALID_VALUE_TYPES,
    MissingDependencyError,
    ModelUnavailableError,
    make_evidence_id,
    validate_evidence_record,
)
from src.extraction.geometry import Box, compute_crop_box_px
from src.extraction.layout import RenderedPage, render_page


class ChartParserAdapter(Protocol):
    """Protocol isolating chart/map recognition models (PaddleOCR-VL-1.6 / PP-Chart2Table)."""

    model_name: str
    model_version: str
    device: str

    def parse_chart(self, crop_image: Any, context: Mapping[str, Any]) -> dict[str, Any]:
        """Return structured chart/map observations (`observations` list)."""
        ...

    def unload(self) -> None:
        """Release model memory if loaded."""
        ...


class VlmFallbackAdapter(Protocol):
    """Protocol isolating optional local visual reasoning fallback (Qwen3.5-4B)."""

    model_name: str
    model_version: str
    device: str

    def resolve_visual(self, crop_image: Any, context: Mapping[str, Any]) -> dict[str, Any]:
        """Return structured observations or unresolved status."""
        ...

    def unload(self) -> None:
        """Release model memory if loaded."""
        ...


class PaddleChartVlAdapter:
    """Adapter for PaddleOCR-VL-1.6 chart recognition."""

    def __init__(self, device: str = "cpu") -> None:
        self.model_name = "paddleocr_vl_1_6"
        self.model_version = "0.9B-configured"
        self.device = device
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from paddleocr import PaddleOCRVL
        except ImportError as exc:
            raise MissingDependencyError(
                "PaddleOCRVL is not installed; cannot load paddleocr_vl_1_6 chart parser."
            ) from exc
        try:
            paddle_dev = "gpu" if self.device == "cuda" else self.device
            self._model = PaddleOCRVL(device=paddle_dev)
        except TypeError:
            self._model = PaddleOCRVL()
        except Exception as exc:
            raise ModelUnavailableError(
                f"Failed loading PaddleOCRVL ({type(exc).__name__}: {exc})"
            ) from exc

    def parse_chart(self, crop_image: Any, context: Mapping[str, Any]) -> dict[str, Any]:
        self._ensure_loaded()
        import numpy as np

        img_input = np.asarray(crop_image.convert("RGB")) if hasattr(crop_image, "convert") else np.asarray(crop_image)
        raw_results = list(self._model.predict(img_input) or [])
        texts: list[str] = []
        for res in raw_results:
            data = res.json if hasattr(res, "json") else res
            if isinstance(data, Mapping) and "res" in data:
                data = data["res"]
            if isinstance(data, Mapping):
                for blk in data.get("parsing_res_list") or []:
                    content = str(blk.get("block_content") or blk.get("text") or "").strip()
                    if content:
                        texts.append(content)
        combined = "\n".join(texts).strip()
        observations = (
            [
                {
                    "chart_id": context.get("identifier"),
                    "raw_text": combined,
                    "value": combined if combined else None,
                    "value_type": "unresolved" if not combined else "estimate",
                    "method": self.model_name,
                }
            ]
            if combined
            else []
        )
        return {"raw_text": combined, "observations": observations}

    def unload(self) -> None:
        self._model = None


class PPChart2TableAdapter:
    """Adapter for existing PP-Chart2Table path."""

    def __init__(self, device: str = "cpu") -> None:
        self.model_name = "pp_chart2table"
        self.model_version = "configured"
        self.device = device
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from paddleocr import PPStructureV3
        except ImportError as exc:
            raise MissingDependencyError(
                "paddleocr (PP-Chart2Table/PPStructureV3) is not installed."
            ) from exc
        try:
            paddle_dev = "gpu" if self.device == "cuda" else self.device
            self._model = PPStructureV3(device=paddle_dev)
        except Exception as exc:
            raise ModelUnavailableError(
                f"Failed loading PP-Chart2Table ({type(exc).__name__}: {exc})"
            ) from exc

    def parse_chart(self, crop_image: Any, context: Mapping[str, Any]) -> dict[str, Any]:
        self._ensure_loaded()
        import numpy as np

        img_input = np.asarray(crop_image.convert("RGB")) if hasattr(crop_image, "convert") else np.asarray(crop_image)
        raw_results = list(self._model.predict(img_input) or [])
        texts: list[str] = []
        for res in raw_results:
            data = res.json if hasattr(res, "json") else res
            if isinstance(data, Mapping) and "res" in data:
                data = data["res"]
            if isinstance(data, Mapping):
                for blk in data.get("parsing_res_list") or []:
                    content = str(blk.get("block_content") or blk.get("text") or "").strip()
                    if content:
                        texts.append(content)
        combined = "\n".join(texts).strip()
        observations = (
            [
                {
                    "chart_id": context.get("identifier"),
                    "raw_text": combined,
                    "value": combined if combined else None,
                    "value_type": "unresolved" if not combined else "estimate",
                    "method": self.model_name,
                }
            ]
            if combined
            else []
        )
        return {"raw_text": combined, "observations": observations}

    def unload(self) -> None:
        self._model = None


class QwenVlmFallbackAdapter:
    """Optional local Qwen3.5-4B visual fallback; never fabricates output when unavailable."""

    def __init__(self, device: str = "cpu", model_id: str = "Qwen/Qwen3.5-4B") -> None:
        self.model_name = "qwen3_5_4b"
        self.model_version = model_id
        self.device = device
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import transformers  # noqa: F401
        except ImportError as exc:
            raise MissingDependencyError(
                "transformers is not installed; Qwen3.5-4B visual fallback is unavailable."
            ) from exc
        raise ModelUnavailableError(
            "Qwen3.5-4B local model path is not pre-loaded; refusing implicit model download."
        )

    def resolve_visual(self, crop_image: Any, context: Mapping[str, Any]) -> dict[str, Any]:
        del crop_image, context
        self._ensure_loaded()
        return {"observations": []}

    def unload(self) -> None:
        self._model = None


def build_chart_adapter(config: ExtractionConfig) -> ChartParserAdapter:
    """Construct the configured chart parser."""
    if config.chart_backend == "paddleocr_vl_1_6":
        return PaddleChartVlAdapter(device=config.device)
    if config.chart_backend == "pp_chart2table":
        return PPChart2TableAdapter(device=config.device)
    raise ValueError(f"Unsupported chart_backend: {config.chart_backend}")


def build_vlm_fallback(config: ExtractionConfig) -> VlmFallbackAdapter | None:
    """Construct optional local VLM fallback if enabled."""
    if config.vlm_fallback_backend is None:
        return None
    if config.vlm_fallback_backend == "qwen3_5_4b":
        return QwenVlmFallbackAdapter(device=config.device)
    raise ValueError(f"Unsupported vlm_fallback_backend: {config.vlm_fallback_backend}")


def crop_region_image(
    rendered: RenderedPage,
    bbox_pt: Box,
    crop_path: Path,
    padding_pt: float,
) -> tuple[Any, dict[str, Any]]:
    """Crop a visual region (including title/axes/legend padding) and save PNG crop."""
    crop_px = compute_crop_box_px(bbox_pt, rendered.transform, padding_pt=padding_pt)
    crop_img = rendered.image.crop(crop_px)
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    crop_img.save(crop_path)
    meta = {
        "crop_box_px": list(crop_px),
        "padding_pt": padding_pt,
        "dpi": rendered.transform.dpi,
    }
    return crop_img, meta


def _observations_disagree(
    obs_a: Sequence[Mapping[str, Any]],
    obs_b: Sequence[Mapping[str, Any]],
) -> bool:
    if len(obs_a) != len(obs_b):
        return True
    for a, b in zip(obs_a, obs_b):
        if (
            a.get("series") != b.get("series")
            or a.get("period") != b.get("period")
            or a.get("entity") != b.get("entity")
            or str(a.get("value")) != str(b.get("value"))
            or a.get("unit") != b.get("unit")
        ):
            return True
    return False


def parse_chart(
    rendered: RenderedPage,
    visual_region: Mapping[str, Any],
    page_meta: Mapping[str, Any],
    chart_adapter: ChartParserAdapter,
    crop_dir: Path,
    config: ExtractionConfig,
    *,
    vlm_fallback: VlmFallbackAdapter | None = None,
    pdf_path: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stage 2.5: Crop chart/map with context, parse series/values, and handle disagreements safely."""
    document_id = str(page_meta["document_id"])
    filename = str(page_meta["filename"])
    pdf_page = int(page_meta["pdf_page"])
    printed_page = page_meta.get("printed_page")
    region_id = str(visual_region["region_id"])
    bbox_list = list(visual_region["bbox"])
    bbox: Box = (float(bbox_list[0]), float(bbox_list[1]), float(bbox_list[2]), float(bbox_list[3]))

    crop_file = crop_dir / f"{region_id}.png"
    crop_rel = f"pages/{document_id}/{pdf_page:04d}/{region_id}.png"
    crop_img, crop_meta = crop_region_image(
        rendered, bbox, crop_file, padding_pt=config.crop_padding_pt
    )

    context = {
        "document_id": document_id,
        "pdf_page": pdf_page,
        "region_id": region_id,
        "label": visual_region.get("label"),
        "caption": visual_region.get("caption"),
        "identifier": visual_region.get("identifier"),
        "crop_meta": crop_meta,
    }

    parsed = chart_adapter.parse_chart(crop_img, context)
    observations = list(parsed.get("observations") or [])
    errors: list[dict[str, Any]] = []
    disagreement = False

    needs_resolution = (
        not observations
        or any(obs.get("value_type") == "unresolved" for obs in observations)
    )

    # On unresolved readings, inspect a higher-resolution crop once if source PDF is provided.
    if needs_resolution and pdf_path is not None and config.max_retry_dpi > rendered.transform.dpi:
        hi_res = render_page(
            pdf_path, int(page_meta["page_index"]), dpi=config.max_retry_dpi, document_id=document_id
        )
        try:
            hi_crop, _ = crop_region_image(
                hi_res, bbox, crop_file, padding_pt=config.crop_padding_pt
            )
            hi_parsed = chart_adapter.parse_chart(hi_crop, {**context, "retry_dpi": config.max_retry_dpi})
            hi_obs = list(hi_parsed.get("observations") or [])
            if hi_obs and observations and _observations_disagree(observations, hi_obs):
                disagreement = True
                # Retain both candidate readings rather than silently overwriting.
                observations = [*observations, *hi_obs]
            elif hi_obs and not observations:
                observations = hi_obs
        finally:
            hi_res.close()

    # Optional VLM fallback only if still unresolved and configured; never load two VLMs together.
    still_unresolved = not observations or any(obs.get("value_type") == "unresolved" for obs in observations)
    if still_unresolved and vlm_fallback is not None:
        if config.unload_vlm_between_models:
            chart_adapter.unload()
        try:
            fb_out = vlm_fallback.resolve_visual(crop_img, context)
            fb_obs = list(fb_out.get("observations") or [])
            if fb_obs and observations and _observations_disagree(observations, fb_obs):
                disagreement = True
                observations = [*observations, *fb_obs]
            elif fb_obs and not observations:
                observations = fb_obs
        finally:
            if config.unload_vlm_between_models:
                vlm_fallback.unload()

    records: list[dict[str, Any]] = []
    if not observations:
        records.append(
            validate_evidence_record(
                {
                    "evidence_id": make_evidence_id(document_id, pdf_page, region_id, "vis001"),
                    "document_id": document_id,
                    "filename": filename,
                    "pdf_page": pdf_page,
                    "printed_page": printed_page,
                    "region_id": region_id,
                    "type": "chart_observation" if visual_region.get("label") == "chart" else "visual_region",
                    "chart_id": visual_region.get("identifier"),
                    "raw_text": visual_region.get("caption"),
                    "series": None,
                    "period": None,
                    "entity": None,
                    "value": None,
                    "unit": None,
                    "value_type": "unresolved",
                    "bbox": bbox_list,
                    "bbox_space": BBOX_SPACE,
                    "location_precision": "region",
                    "crop_path": crop_rel,
                    "method": getattr(chart_adapter, "model_name", config.chart_backend),
                    "verification_status": "needs_review",
                    "reason": "unresolved_visual_observation",
                },
                page_width=rendered.transform.page_width_pt,
                page_height=rendered.transform.page_height_pt,
            )
        )
        return records, errors

    for idx, obs in enumerate(observations, start=1):
        val_type = str(obs.get("value_type") or "unresolved")
        if val_type not in VALID_VALUE_TYPES:
            val_type = "unresolved"
        is_unresolved = val_type == "unresolved" or disagreement or obs.get("value") is None
        verification_status = "needs_review" if is_unresolved else "extracted"

        rec = validate_evidence_record(
            {
                "evidence_id": make_evidence_id(document_id, pdf_page, region_id, f"vis{idx:03d}"),
                "document_id": document_id,
                "filename": filename,
                "pdf_page": pdf_page,
                "printed_page": printed_page,
                "region_id": region_id,
                "type": "map_observation" if obs.get("is_map") else "chart_observation",
                "chart_id": obs.get("chart_id") or visual_region.get("identifier"),
                "raw_text": obs.get("raw_text") or visual_region.get("caption"),
                "series": obs.get("series"),
                "period": obs.get("period"),
                "entity": obs.get("entity"),
                "value": obs.get("value"),
                "unit": obs.get("unit"),
                "value_type": val_type,
                "legend_interval": obs.get("legend_interval"),
                "bbox": bbox_list,
                "bbox_space": BBOX_SPACE,
                "location_precision": "region",
                "crop_path": crop_rel,
                "method": obs.get("method") or getattr(chart_adapter, "model_name", config.chart_backend),
                "verification_status": verification_status,
                "reason": "candidate_disagreement" if disagreement else ("unresolved_reading" if is_unresolved else None),
            },
            page_width=rendered.transform.page_width_pt,
            page_height=rendered.transform.page_height_pt,
        )
        records.append(rec)

    return records, errors
