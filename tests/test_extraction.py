"""End-to-end mocked Phase 2 tests covering mixed charts, scans, blanks, errors, and OOM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.extraction.config import ExtractionConfig
from src.extraction.contracts import MissingDependencyError, validate_inputs
from src.extraction.evaluate import compute_cer, evaluate_chart_observations, evaluate_detection_iou, evaluate_run
from src.extraction.pipeline import run_extraction
from src.inspection.config import InspectionConfig
from src.inspection.pdf_inspector import inspect_corpus
from tests.conftest import build_mixed_chart_pdf, build_scanned_image_pdf, build_text_pdf


class _MockLayoutDetector:
    model_name = "mock_heron"
    model_version = "1.0"
    device = "cpu"

    def __init__(self, mode: str = "normal") -> None:
        self.mode = mode

    def detect(self, image: Any, page_meta: Any) -> list[dict[str, Any]]:
        w, h = image.size
        if self.mode == "bad_box":
            return [{"label": "text", "bbox": [-50.0, 0.0, w + 100.0, h + 100.0], "score": 0.9}]
        fname = page_meta["filename"]
        if fname == "mixed.pdf":
            return [
                {"label": "picture", "bbox": [w * 0.1, h * 0.15, w * 0.85, h * 0.4], "score": 0.95},
                {"label": "caption", "bbox": [w * 0.1, h * 0.10, w * 0.85, h * 0.14], "text_hint": "Chart IV.12: Onion", "score": 0.92},
                {"label": "picture", "bbox": [w * 0.1, h * 0.55, w * 0.85, h * 0.82], "score": 0.94},
                {"label": "caption", "bbox": [w * 0.1, h * 0.50, w * 0.85, h * 0.54], "text_hint": "Chart IV.13: Tomato", "score": 0.91},
            ]
        if fname == "scan.pdf":
            return [{"label": "text", "bbox": [w * 0.05, h * 0.05, w * 0.95, h * 0.95], "score": 0.9}]
        return [{"label": "text", "bbox": [w * 0.08, h * 0.08, w * 0.92, h * 0.9], "score": 0.9}]

    def unload(self) -> None:
        pass


class _MockOcrAdapter:
    model_name = "mock_paddleocr_vl"
    model_version = "1.6"
    device = "cpu"

    def recognize(self, image_crop: Any, region_meta: Any) -> dict[str, Any]:
        del image_crop, region_meta
        return {
            "lines": [
                {"text": "Table 4.6 Executed 360 mm (Existing)", "bbox_px": [10.0, 10.0, 200.0, 30.0]}
            ],
            "full_text": "Table 4.6 Executed 360 mm (Existing)",
        }

    def unload(self) -> None:
        pass


class _MockChartAdapter:
    model_name = "mock_chart_vl"
    model_version = "1.6"
    device = "cpu"

    def parse_chart(self, crop_image: Any, context: Any) -> dict[str, Any]:
        del crop_image
        cid = context.get("identifier") or "IV.12"
        if cid == "IV.13":
            return {
                "observations": [
                    {
                        "chart_id": "IV.13",
                        "series": "India",
                        "entity": "tomato",
                        "period": "2023-24",
                        "value": "21.3",
                        "unit": "million tonnes",
                        "value_type": "exact_label",
                    }
                ]
            }
        return {
            "observations": [
                {
                    "chart_id": "IV.12",
                    "series": "India",
                    "entity": "onion",
                    "period": "2021-22",
                    "value": "31.7",
                    "unit": "million tonnes",
                    "value_type": "exact_label",
                }
            ]
        }

    def unload(self) -> None:
        pass


class _OomOnceDetector(_MockLayoutDetector):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def detect(self, image: Any, page_meta: Any) -> list[dict[str, Any]]:
        self.calls += 1
        if self.calls == 1:
            raise MemoryError("Simulated VRAM/RAM OOM at 300 DPI")
        return super().detect(image, page_meta)


def test_mocked_end_to_end_pipeline_and_resume(tmp_path: Path) -> None:
    data_dir = tmp_path / "Data"
    insp_dir = tmp_path / "artifacts" / "inspection"
    ext_root = tmp_path / "artifacts" / "extraction"

    build_mixed_chart_pdf(data_dir / "mixed.pdf")
    build_scanned_image_pdf(data_dir / "scan.pdf")
    build_text_pdf(
        data_dir / "prose_and_blank.pdf",
        [
            ["External Sector", "127", "India-Mauritius total trade stood at USD 554.5 million in FY23."],
            ["This page has been left blank"],
        ],
    )

    inspect_corpus(
        InspectionConfig(
            input_dir=data_dir,
            output_dir=insp_dir,
            expected_reference_pdfs=None,
            expected_reference_pages=None,
        ),
        write_output=True,
        run_evaluation=True,
    )

    validated = validate_inputs(insp_dir, data_dir)
    assert validated.is_valid is True

    cfg = ExtractionConfig(
        input_dir=data_dir,
        inspection_dir=insp_dir,
        output_root=ext_root,
        vlm_fallback_backend=None,
    )
    summary = run_extraction(
        cfg,
        run_id="run_test_01",
        layout_detector=_MockLayoutDetector(),
        ocr_adapter=_MockOcrAdapter(),
        chart_adapter=_MockChartAdapter(),
    )
    assert summary["processed_pages"] == 4
    assert summary["skipped_pages"] == 0

    run_dir = ext_root / "run_test_01"
    statuses = {
        (row["filename"], row["pdf_page"]): row["status"]
        for row in [json.loads(ln) for ln in (run_dir / "page_status.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    }
    assert statuses[("prose_and_blank.pdf", 2)] == "skipped_blank"
    assert statuses[("mixed.pdf", 1)] == "complete"
    assert statuses[("scan.pdf", 1)] == "complete"

    # Resume same run -> all 4 pages skipped cleanly.
    resumed = run_extraction(
        cfg,
        run_id="run_test_01",
        resume=True,
        layout_detector=_MockLayoutDetector(),
        ocr_adapter=_MockOcrAdapter(),
        chart_adapter=_MockChartAdapter(),
    )
    assert resumed["processed_pages"] == 0
    assert resumed["skipped_pages"] == 4

    report = evaluate_run(run_dir)
    assert report["checks"][0]["status"] == "PASS"  # source_accounting


def test_missing_model_and_oom_retry_and_bad_box_handling(tmp_path: Path) -> None:
    data_dir = tmp_path / "Data"
    insp_dir = tmp_path / "artifacts" / "inspection"
    ext_root = tmp_path / "artifacts" / "extraction"
    build_scanned_image_pdf(data_dir / "scan.pdf")

    inspect_corpus(
        InspectionConfig(
            input_dir=data_dir,
            output_dir=insp_dir,
            expected_reference_pdfs=None,
            expected_reference_pages=None,
        ),
        write_output=True,
        run_evaluation=False,
    )

    # 1. Missing model adapter fails explicitly rather than fabricating blank success.
    class _MissingDetector(_MockLayoutDetector):
        def detect(self, image: Any, page_meta: Any) -> list[dict[str, Any]]:
            raise MissingDependencyError("Heron ONNX missing")

    cfg = ExtractionConfig(
        input_dir=data_dir,
        inspection_dir=insp_dir,
        output_root=ext_root,
        vlm_fallback_backend=None,
    )
    run_extraction(
        cfg,
        run_id="run_missing_model",
        layout_detector=_MissingDetector(),
        ocr_adapter=_MockOcrAdapter(),
        chart_adapter=_MockChartAdapter(),
    )
    status_row = json.loads((ext_root / "run_missing_model" / "page_status.jsonl").read_text(encoding="utf-8").strip())
    assert status_row["status"] == "failed"

    # 2. OOM on 300 DPI retries once at 150 DPI and succeeds.
    oom_det = _OomOnceDetector()
    run_extraction(
        cfg,
        run_id="run_oom_retry",
        layout_detector=oom_det,
        ocr_adapter=_MockOcrAdapter(),
        chart_adapter=_MockChartAdapter(),
    )
    assert oom_det.calls == 2
    oom_status = json.loads((ext_root / "run_oom_retry" / "page_status.jsonl").read_text(encoding="utf-8").strip())
    assert oom_status["status"] == "complete"

    # 3. Invalid box is logged in errors.jsonl without silently clipping.
    run_extraction(
        cfg,
        run_id="run_bad_box",
        layout_detector=_MockLayoutDetector(mode="bad_box"),
        ocr_adapter=_MockOcrAdapter(),
        chart_adapter=_MockChartAdapter(),
    )
    err_lines = (ext_root / "run_bad_box" / "errors.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(err_lines) == 1
    assert "geometry_validation" in err_lines[0]


def test_chart_and_cer_and_iou_evaluation_metrics() -> None:
    assert compute_cer("", "abc") is None
    assert compute_cer("10,08,558", "10,08,558") == 0.0
    assert compute_cer("abcd", "abxd") == 0.25

    det_eval = evaluate_detection_iou(
        [{"label": "picture", "bbox": [10.0, 10.0, 110.0, 110.0]}],
        [{"label": "chart", "bbox": [12.0, 12.0, 112.0, 112.0]}],
    )
    assert det_eval["status"] == "PASS"

    gt = [
        {"chart_id": "IV.12", "series": "India", "period": "2021-22", "value": "31.7", "unit": "million tonnes"},
        {"chart_id": "IV.13", "series": "India", "period": "2023-24", "value": "21.3", "unit": "million tonnes"},
    ]
    # Wrong decimal (3.17 instead of 31.7) & wrong series ("Region" instead of "India").
    pred_bad = [
        {"chart_id": "IV.12", "series": "India", "period": "2021-22", "value": "3.17", "unit": "million tonnes", "value_type": "exact_label", "verification_status": "extracted"},
        {"chart_id": "IV.13", "series": "Region", "period": "2023-24", "value": "21.3", "unit": "million tonnes", "value_type": "exact_label", "verification_status": "extracted"},
    ]
    chart_eval = evaluate_chart_observations(pred_bad, gt)
    assert chart_eval["status"] == "FAIL"
    assert chart_eval["decimal_errors"] == 1
    assert chart_eval["series_swaps"] == 1
