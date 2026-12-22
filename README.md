# IITM_RAG · CIT PS03 Multimodal RAG — Phase 1 & Phase 2

Phase 1 accounts for every source page in `Data/`, profiles text/visual/structural signals using `pypdfium2` on CPU, assigns Phase 2 extraction routes, writes atomic local inventories, and validates corpus integrity and reproducibility.

Source PDFs under `Data/` are treated as strictly read-only.

## Folder Structure

```text
Multimodal-Rag-main/
├── Data/                                   # Read-only source PDFs
├── phase/
│   ├── Phase_01_Inspection_Pipeline.md
│   └── Phase_02_Multimodal_Extraction.md
├── src/
│   ├── __init__.py
│   ├── inspection/                         # Phase 1: dataset inspection & routing
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── pdf_inspector.py
│   │   ├── routing.py
│   │   └── evaluation.py
│   └── extraction/                         # Phase 2: multimodal extraction & checkpoints
│       ├── __init__.py
│       ├── config.py                       # Immutable ExtractionConfig & fingerprint
│       ├── contracts.py                    # Typed records, Phase 1 adapter, inspect_run
│       ├── geometry.py                     # Canonical top-left PDF points, crop/deskew transforms
│       ├── layout.py                       # PDFium page rendering & Heron/PP-StructureV3 adapters
│       ├── text.py                         # Native PDFium text & PaddleOCR-VL-1.6 adapters
│       ├── tables.py                       # Digital/scanned table reconstruction & continuation linking
│       ├── visuals.py                      # Chart/map cropping & Qwen3.5-4B optional fallback
│       ├── storage.py                      # Per-page atomic commits & aggregate JSONL rebuild
│       ├── pipeline.py                     # Resumable orchestrator, bounded retries & CLI
│       └── evaluate.py                     # Stage 2.7 quality gates, IoU/CER & overlay renderer
├── tests/
│   ├── __init__.py
│   ├── conftest.py                         # Synthetic PDF fixture builders
│   ├── fixtures/
│   │   └── phase2_sample_ground_truth.json # Isolated sample checks (evaluation-only)
│   ├── test_pdf_inspector.py
│   ├── test_routing.py
│   ├── test_evaluation.py
│   ├── test_extraction.py                  # Mocked Phase 2 pipeline, errors & OOM retry tests
│   ├── test_geometry.py                    # Round-trip transforms & box validation tests
│   ├── test_tables.py                      # Multi-level headers, scanned cells & continuations
│   └── test_resume.py                      # Atomic commits, interrupted writes & hash invalidation
├── artifacts/
│   ├── inspection/                         # Phase 1 outputs (read-only input to Phase 2)
│   └── extraction/<run_id>/                # Phase 2 outputs (created when Phase 2 runs)
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Setup

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Commands

Run the full Phase 1 dataset inspection (writes all 5 artifacts including `evaluation.json`):

```bash
.venv/bin/python -m src.inspection.pdf_inspector --input-dir Data --output-dir artifacts/inspection
```

Run the test suite:

```bash
.venv/bin/pytest
```

Evaluate saved artifacts and verify two-run reproducibility (`evaluation.json`):

```bash
.venv/bin/python -m src.inspection.evaluation --input-dir Data --output-dir artifacts/inspection --recheck
```

## Output Artifacts (`artifacts/inspection/`)

| File | Description |
|---|---|
| `document_inventory.json` | Discovered PDFs, stable path-derived `document_id`, byte sizes, pre/post SHA-256 digests, page counts, duplicate groups, and open failures |
| `page_inventory.jsonl` | One record per physical page (`page_index` 0-based, `pdf_page` 1-based), optional `printed_page`, `top_left_points` geometry, text quality, visual object signals, captions, `content_candidates`, `routes`, `reason_codes`, and `pending_checks` |
| `inspection_summary.json` | Run metadata, configuration thresholds, corpus/per-document counts, route counts, low-text counts, and error list |
| `review_queue.jsonl` | Failed documents/pages and pages carrying `review` routes or unresolved `pending_checks` for Phase 2 follow-up |
| `evaluation.json` | Automated acceptance checks (`dataset_coverage`, `page_integrity`, `metadata_validity`, `routing_coverage`, `error_handling`, `source_integrity`, `reproducibility`, `phase2_ocr_and_layout_verification`) |

## Key Field Definitions

- **`document_id`**: Deterministic slug + 8-char SHA-256 prefix derived from the relative POSIX path.
- **`pdf_page` vs `page_index`**: `pdf_page = page_index + 1` (1-based physical PDF page for citations; never inferred via constant offset from `printed_page`).
- **`geometry.coordinate_convention`**: `top_left_points` — `(0, 0)` at top-left of the displayed page (after page rotation), coordinates in PDF points (`[x0, y0, x1, y1]`). Unavailable boxes remain `null`.
- **`low_text_flag`**: `stripped_char_count < 50` (diagnostic threshold only; not a scan classifier).
- **`routes`**: Coexisting Phase 2 routes among `native_text`, `layout`, `table`, `visual`, `ocr`, and `review`. Every successfully inspected page receives `layout` (Docling Heron ONNX) in the baseline.

## Phase 2 Commands (Run When Ready)

> Phase 2 requires installing extraction backends (`pdfplumber`, `pillow`, `onnxruntime`, `docling-ibm-models`, `paddleocr`, etc.) in `.venv` before running against `Data/`.

Run the 5-page sample extraction in an isolated `sample_*` run directory:

```bash
.venv/bin/python -m src.extraction.pipeline --sample --device cpu
```

Run the full resumable extraction (example with `--run-id run_001`):

```bash
.venv/bin/python -m src.extraction.pipeline --run-id run_001 --device cpu
```

Audit an active or completed extraction run read-only:

```bash
.venv/bin/python -m src.extraction.pipeline --inspect-only --run-id run_001
```

Resume an interrupted run from validated checkpoints:

```bash
.venv/bin/python -m src.extraction.pipeline --resume --run-id run_001 --device cpu
```

Evaluate a completed Phase 2 run:

```bash
.venv/bin/python -m src.extraction.evaluate --run-dir artifacts/extraction/run_001 --fixtures tests/fixtures/phase2_sample_ground_truth.json
```
