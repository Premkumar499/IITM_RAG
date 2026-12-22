"""Unit tests for table reconstruction, nested headers, continued tables, and cell scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.extraction.config import ExtractionConfig
from src.extraction.evaluate import evaluate_table_cells
from src.extraction.geometry import RenderTransform
from src.extraction.layout import RenderedPage
from src.extraction.tables import link_continued_tables, reconstruct_table


class _FakeTableAdapter:
    model_name = "fake_pdfplumber"

    def __init__(self, tables: list[dict[str, Any]]) -> None:
        self._tables = tables

    def extract_tables(
        self, pdf_path: Path, page_index: int, clip_box: Any = None
    ) -> list[dict[str, Any]]:
        del pdf_path, page_index, clip_box
        return self._tables


class _FakeScanTableOcr:
    model_name = "fake_ocr"
    model_version = "1.0"
    device = "cpu"

    def __init__(self, table_rows: list[list[str | None]] | None) -> None:
        self._rows = table_rows

    def recognize(self, image_crop: Any, region_meta: Any) -> dict[str, Any]:
        del image_crop, region_meta
        return {"table_rows": self._rows, "full_text": ""}

    def unload(self) -> None:
        pass


class _FakeImage:
    def crop(self, box: tuple[int, int, int, int]) -> "_FakeImage":
        del box
        return self

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"PNG")


def test_digital_table_multilevel_headers_and_indian_commas(tmp_path: Path) -> None:
    fake_tables = [
        {
            "bbox": [50.0, 120.0, 520.0, 300.0],
            "rows": [
                ["Pendency of cases", "Pendency of cases", "Cases settled"],
                ["Category", "Amount locked (₹ in crore)", "Percentage"],
                ["Total cases", "10,08,558", "25.6%"],
            ],
            "cell_boxes": None,
        }
    ]
    recs, errs = reconstruct_table(
        tmp_path / "dummy.pdf",
        0,
        {"region_id": "r01", "bbox": [50.0, 120.0, 520.0, 300.0], "caption": "Table 6.1: Pendency"},
        {
            "document_id": "cag08",
            "filename": "cag_report08_vivad_se_vishwas_p1-150.pdf",
            "pdf_page": 98,
            "printed_page": "82",
            "width_pt": 595.0,
            "height_pt": 842.0,
            "text_source": "native_text",
        },
        native_adapter=_FakeTableAdapter(fake_tables),  # type: ignore[arg-type]
    )
    assert errs == []
    assert len(recs) == 3
    amt_cell = recs[1]
    assert amt_cell["row_header"] == "Total cases"
    assert "Amount locked" in str(amt_cell["column_header"])
    assert amt_cell["raw_text"] == "10,08,558"
    assert amt_cell["value"] == 1008558.0
    assert amt_cell["unit"] == "₹ in crore"
    assert recs[2]["unit"] == "%"


def test_scanned_table_preserves_unreadable_cell_with_crop(tmp_path: Path) -> None:
    rendered = RenderedPage(
        document_id="annex",
        pdf_page=6,
        page_index=5,
        image=_FakeImage(),
        transform=RenderTransform(595.0, 842.0, 0, 300, 2480, 3508),
    )
    recs, _ = reconstruct_table(
        tmp_path / "annex.pdf",
        5,
        {"region_id": "r02", "bbox": [40.0, 80.0, 540.0, 700.0], "caption": "Table 4.6 (mm)"},
        {
            "document_id": "annex",
            "filename": "annexure_scanned.pdf",
            "pdf_page": 6,
            "printed_page": "95",
            "width_pt": 595.0,
            "height_pt": 842.0,
            "text_source": "image_only",
        },
        rendered=rendered,
        ocr_adapter=_FakeScanTableOcr(
            [
                ["Provision", "Department executed"],
                ["535 mm non-bituminous provision", None],
            ]
        ),
        crop_dir=tmp_path / "pages" / "annex" / "0006",
        config=ExtractionConfig(),
    )
    unreadable = recs[1]
    assert unreadable["raw_text"] is None
    assert unreadable["verification_status"] == "needs_review"
    assert unreadable["reason"] == "unreadable_cell"
    assert unreadable["crop_path"] == "pages/annex/0006/r02.png"


def test_link_continued_tables_requires_matching_title_headers_and_unit() -> None:
    linked = link_continued_tables(
        [
            {"document_id": "d1", "pdf_page": 10, "region_id": "r01", "title": "Table 1.1: Debt", "headers": ["Year", "Amount"], "unit": "crore"},
            {"document_id": "d1", "pdf_page": 11, "region_id": "r01", "title": "Table 1.1: Debt (contd.)", "headers": ["Year", "Amount"], "unit": "crore"},
            {"document_id": "d1", "pdf_page": 12, "region_id": "r01", "title": "Table 1.2: Deficit", "headers": ["Year", "Amount"], "unit": "crore"},
        ]
    )
    assert linked[0]["continued_table_group_id"] == linked[1]["continued_table_group_id"]
    assert linked[1]["continuation_of_page"] == 10
    assert linked[2]["continued_table_group_id"] != linked[1]["continued_table_group_id"]
    assert linked[2]["continuation_of_page"] is None


def test_evaluate_table_cells_rejects_wrong_column() -> None:
    pred = [
        {"row_header": "Total", "column_header": "Cases", "value": "100", "qualifier": "", "unit": ""},
    ]
    gt = [
        {"row_header": "Total", "column_header": "Amount", "value": "100", "qualifier": "", "unit": ""},
    ]
    res = evaluate_table_cells(pred, gt)
    assert res["status"] == "FAIL"
    assert res["matched"] == 0
