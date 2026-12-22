"""Configuration and fingerprint hashing for Phase 2 multimodal extraction."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION = "2.0.0"
CODE_VERSION = "0.1.0"
BBOX_SPACE = "pdf_points_top_left"

VALID_LAYOUT_BACKENDS: tuple[str, ...] = ("docling_heron_onnx", "pp_structure_v3")
VALID_OCR_BACKENDS: tuple[str, ...] = ("paddleocr_vl_1_6", "paddleocr")
VALID_CHART_BACKENDS: tuple[str, ...] = ("paddleocr_vl_1_6", "pp_chart2table")
VALID_TABLE_BACKENDS: tuple[str, ...] = ("pdfplumber",)


@dataclass(frozen=True)
class ExtractionConfig:
    """Immutable configuration for a Phase 2 extraction run."""

    input_dir: Path = Path("Data")
    inspection_dir: Path = Path("artifacts/inspection")
    output_root: Path = Path("artifacts/extraction")
    layout_backend: str = "docling_heron_onnx"
    layout_model_dir: Path | None = None
    ocr_backend: str = "paddleocr_vl_1_6"
    chart_backend: str = "paddleocr_vl_1_6"
    table_backend: str = "pdfplumber"
    vlm_fallback_backend: str | None = "qwen3_5_4b"
    device: str = "cpu"
    native_render_dpi: int = 150
    scan_render_dpi: int = 300
    max_retry_dpi: int = 400
    crop_padding_pt: float = 8.0
    duplicate_iou_threshold: float = 0.85
    gpu_batch_size: int = 1
    cpu_workers: int = 1
    unload_vlm_between_models: bool = True
    schema_version: str = SCHEMA_VERSION
    code_version: str = CODE_VERSION

    def __post_init__(self) -> None:
        if self.layout_backend not in VALID_LAYOUT_BACKENDS:
            raise ValueError(f"Unsupported layout_backend: {self.layout_backend}")
        if self.ocr_backend not in VALID_OCR_BACKENDS:
            raise ValueError(f"Unsupported ocr_backend: {self.ocr_backend}")
        if self.chart_backend not in VALID_CHART_BACKENDS:
            raise ValueError(f"Unsupported chart_backend: {self.chart_backend}")
        if self.table_backend not in VALID_TABLE_BACKENDS:
            raise ValueError(f"Unsupported table_backend: {self.table_backend}")
        if self.gpu_batch_size < 1:
            raise ValueError("gpu_batch_size must be >= 1")
        if self.cpu_workers < 1:
            raise ValueError("cpu_workers must be >= 1")
        if self.native_render_dpi <= 0 or self.scan_render_dpi <= 0:
            raise ValueError("Render DPI must be positive")

    def to_dict(self) -> dict[str, object]:
        """Serialize configuration to a JSON-friendly dictionary."""
        return {
            "input_dir": str(self.input_dir),
            "inspection_dir": str(self.inspection_dir),
            "output_root": str(self.output_root),
            "layout_backend": self.layout_backend,
            "layout_model_dir": str(self.layout_model_dir) if self.layout_model_dir else None,
            "ocr_backend": self.ocr_backend,
            "chart_backend": self.chart_backend,
            "table_backend": self.table_backend,
            "vlm_fallback_backend": self.vlm_fallback_backend,
            "device": self.device,
            "native_render_dpi": self.native_render_dpi,
            "scan_render_dpi": self.scan_render_dpi,
            "max_retry_dpi": self.max_retry_dpi,
            "crop_padding_pt": self.crop_padding_pt,
            "duplicate_iou_threshold": self.duplicate_iou_threshold,
            "gpu_batch_size": self.gpu_batch_size,
            "cpu_workers": self.cpu_workers,
            "unload_vlm_between_models": self.unload_vlm_between_models,
            "schema_version": self.schema_version,
            "code_version": self.code_version,
            "bbox_space": BBOX_SPACE,
        }

    def compute_fingerprint(self) -> str:
        """Compute deterministic fingerprint for checkpoint compatibility checks."""
        stable_fields = {
            "layout_backend": self.layout_backend,
            "layout_model_dir": str(self.layout_model_dir) if self.layout_model_dir else None,
            "ocr_backend": self.ocr_backend,
            "chart_backend": self.chart_backend,
            "table_backend": self.table_backend,
            "vlm_fallback_backend": self.vlm_fallback_backend,
            "device": self.device,
            "native_render_dpi": self.native_render_dpi,
            "scan_render_dpi": self.scan_render_dpi,
            "max_retry_dpi": self.max_retry_dpi,
            "crop_padding_pt": self.crop_padding_pt,
            "duplicate_iou_threshold": self.duplicate_iou_threshold,
            "schema_version": self.schema_version,
        }
        payload = json.dumps(stable_fields, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
