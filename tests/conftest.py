"""Synthetic PDF builders for Phase 1 tests (never touches Data/)."""

from __future__ import annotations

import ctypes
from pathlib import Path

import pypdfium2 as pdfium


def build_text_pdf(path: Path, pages_lines: list[list[str]], width: int = 612, height: int = 792) -> Path:
    """Create a minimal multi-page PDF with real extractable Helvetica text lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"<< /Type /Catalog /Pages 2 0 R >>")
    assert catalog_id == 1
    pages_placeholder_idx = add_obj(b"")  # 2 0 obj
    assert pages_placeholder_idx == 2
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for lines in pages_lines:
        stream_cmds = ["BT", "/F1 11 Tf", "72 740 Td", "14 TL"]
        for i, line in enumerate(lines):
            escaped = (
                line.replace("\\", "\\\\")
                .replace("(", "\\(")
                .replace(")", "\\)")
            )
            if i == 0:
                stream_cmds.append(f"({escaped}) Tj")
            else:
                stream_cmds.append(f"T* ({escaped}) Tj")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1", errors="replace")
        content_id = add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")

    pdf_bytes = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(pdf_bytes))
        pdf_bytes.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        pdf_bytes.extend(body)
        pdf_bytes.extend(b"\nendobj\n")

    xref_pos = len(pdf_bytes)
    pdf_bytes.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf_bytes.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf_bytes.extend(f"{offset:010d} 00000 n \n".encode("ascii"))

    pdf_bytes.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(bytes(pdf_bytes))
    return path


def build_scanned_image_pdf(path: Path, width: int = 595, height: int = 842) -> Path:
    """Create a synthetic image-only PDF page with a full-page raster image and no text."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument.new()
    try:
        page = doc.new_page(width, height)
        bitmap = pdfium.PdfBitmap.new_native(100, 140, pdfium.raw.FPDFBitmap_BGR)
        ctypes.memset(bitmap.buffer, 220, 100 * 140 * 3)
        img_obj = pdfium.PdfImage.new(doc)
        img_obj.set_bitmap(bitmap)
        img_obj.set_matrix(pdfium.PdfMatrix(width, 0, 0, height, 0, 0))
        page.insert_obj(img_obj)
        page.gen_content()
        page.close()
        bitmap.close()
        doc.save(path)
    finally:
        doc.close()
    return path


def build_mixed_chart_pdf(path: Path, width: int = 576, height: int = 792) -> Path:
    """Create a synthetic page with native text, Chart caption, and an embedded raster image."""
    tmp_text = path.with_suffix(".text_tmp.pdf")
    build_text_pdf(
        tmp_text,
        [
            [
                "Economic Survey 2024-25",
                "126",
                "Chart IV.12: Trends in onion production across regions",
                "4.17. The price pressures remained high in recent quarters due to supply issues.",
                "Chart IV.13: Trends in tomato production across regions",
            ]
        ],
        width=width,
        height=height,
    )
    doc = pdfium.PdfDocument(tmp_text)
    try:
        page = doc[0]
        bitmap = pdfium.PdfBitmap.new_native(80, 50, pdfium.raw.FPDFBitmap_BGR)
        ctypes.memset(bitmap.buffer, 180, 80 * 50 * 3)
        img_obj = pdfium.PdfImage.new(doc)
        img_obj.set_bitmap(bitmap)
        img_obj.set_matrix(pdfium.PdfMatrix(320, 0, 0, 180, 72, 420))
        page.insert_obj(img_obj)
        page.gen_content()
        page.close()
        bitmap.close()
        doc.save(path)
    finally:
        doc.close()
        tmp_text.unlink(missing_ok=True)
    return path
