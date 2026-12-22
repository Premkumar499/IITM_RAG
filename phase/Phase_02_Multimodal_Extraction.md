# Phase 2 of 8 — Multimodal data extraction

**CIT PS03 · Antigravity development guide · Local files only**

Turn the Phase 1 page inventory into evidence that a reader can trace to the original PDF. A useful result preserves the text or value, its context, the exact source page and the coordinates required for highlighting.

**Start with Prompt A at the end of this guide.** If an extraction job is active, inspect it read-only. Do not restart it, change its dependencies or write into its output directory.

## Pipeline order

| Stage | Work | Output |
|---|---|---|
| 2.1 | Check the current run and Phase 1 inventories | Validated input list and run manifest |
| 2.2 | Render pages and detect regions | Region records and coordinate transforms |
| 2.3 | Extract native text and scanned text | Ordered text blocks with source boxes |
| 2.4 | Reconstruct digital and scanned tables | Cells linked to headers and units |
| 2.5 | Interpret charts, maps and complex regions | Crops and supported observations |
| 2.6 | Reconcile evidence and save checkpoints | Validated local files and review queue |
| 2.7 | Evaluate the sample, then the complete collection | Quality report and Phase 3 handoff |

Do not implement chunking, embeddings, Groq calls, retrieval, agents, databases or frontend work in this phase. Preserve the inputs those later stages need. All acceptance thresholds below are proposed engineering gates, not measured results or organizer rules.

## Preserve the existing implementation

The Phase 1 plan and the reported running code refer to different extraction configurations. Use the repository and the active run manifest as the authority for what actually ran.

| Component | Instruction |
|---|---|
| PDFium via pypdfium2 | Keep native text extraction, page geometry and rendering. |
| Docling Layout Heron ONNX | Preserve the planned detector where configured. If PP-StructureV3 already provides layout, keep that path. Run one primary detector per page. |
| OpenCV and pdfplumber | Retain existing image preprocessing and digital table extraction. |
| PaddleOCR, PP-StructureV3 and PP-Chart2Table | These were reported in the CPU implementation. Preserve working paths, settings, cached models and output contracts. |
| PaddleOCR-VL-1.6-0.9B | Preserve this planned option for difficult scans and chart regions if configured. Do not treat it as interchangeable with PP-StructureV3 or silently install it. |
| Qwen3.5-4B | Keep as an optional local fallback for unresolved visual relationships if available. Never fabricate output when the model is unavailable. |

Use the existing environment. Do not assume the reported Apple Silicon CPU run has moved to the RTX 4050. On the 6 GB GPU, start with one crop at a time, measure peak VRAM and avoid loading both vision models together. Preserve an existing CPU path. Record the actual runtime, device, model versions and settings. Do not silently change models mid-run.

## Folder structure

Reuse equivalent files already present. These names describe responsibilities. Avoid a second implementation simply to match this tree.

~~~text
project/
  Data/                              original PDFs, read only
  src/
    inspection/                      existing Phase 1
    extraction/
      __init__.py
      pipeline.py                    orchestration and CLI entry point
      contracts.py                   typed records and validation
      layout.py                      page rendering and region detection
      geometry.py                    source and crop transforms
      text.py                        digital text and recognition
      tables.py                      header and cell reconstruction
      visuals.py                     charts, maps and visual fallback
      storage.py                     checkpoints and atomic writes
      evaluate.py                    independent quality checks
  tests/
    test_pdf_inspector.py            existing regression suite
    test_extraction.py               existing tests
    test_geometry.py
    test_tables.py
    test_resume.py
    fixtures/                        synthetic or reviewed examples
  artifacts/
    inspection/                      Phase 1 inventories, read only
    extraction/<run_id>/
      manifest.json
      pages/<document_id>/<page>/    committed page records and crops
      evidence.jsonl
      page_status.jsonl
      review_queue.jsonl
      errors.jsonl
      evaluation.json
      evaluation.md
      overlays/                      sampled visual checks
  README.md
  requirements.txt
~~~

## 2.1 — Validate the inputs

1. Read document_inventory.json, page_inventory.jsonl, inspection_summary.json and the review queue if available. Map existing field names in one adapter.
2. Resolve paths relative to the configured source root. Preserve original filenames, hashes and IDs. Verify that each inventory page belongs to a known PDF.
3. Check for a live worker, recent completed pages, logs and compatible checkpoints. A previous update mentioned task-140. Its current state is unknown. Elapsed time alone does not prove a stall.
4. Freeze a run manifest containing source hashes, configuration, schema version, model identifiers and code version. Keep practice questions and answers outside the extraction process.

**Evaluate:** Count unique documents and physical pages. Report missing, duplicate, changed and unreadable inputs separately.

**Accept:** For the original snapshot, account for 10 PDFs and 1,020 physical pages. No unexplained mismatches or duplicate keys. If Phase 1 left OCR-dependent checks open, carry them into Phase 2 instead of treating them as failed inspections.

## 2.2 — Detect regions and preserve geometry

Render one page at a time. Use the configured layout detector. Match its boxes to native words, captions and Phase 1 hints. A page may contain text, several distinct charts and a table. A picture detection alone does not prove that the region is a chart.

- Store the physical page starting at 1 and printed label separately. Preserve width, height, rotation and crop box.
- Use one documented canonical space, preferably top-left PDF page points. Save transforms for rendering, cropping, padding, scaling and deskew.
- Map model coordinates back through the inverse transforms. For rotated boxes, transform all four corners. Preserve polygons when useful.
- Keep separate regions for nearby figures. Attach their captions and legends. Suppress duplicate detector boxes without deleting meaningful nested cells.
- Render sample overlays on the original pages before accepting the geometry.

**Evaluate:** Review detection recall on manually marked regions. Match predictions one-to-one by class at intersection over union (IoU) ≥ 0.50. Count a chart as a picture for the detector check, then verify its chart identity separately.

**Accept:** All four critical regions in the sample below are located. Every emitted box is finite, ordered and inside its page. Synthetic coordinate round trips must be within one rendered pixel. Ground truth unavailable means pending.

## 2.3 — Extract native and scanned text

Use native text wherever the text layer is readable. Route only image-based or unreliable regions to the configured OCR path. On a scan, start at 300 DPI if memory permits. Deskew only where needed and preserve the inverse transform.

Preserve original words, line order, Indian comma grouping, decimals, minus signs, percentages, currency, footnotes and qualifiers. Keep OCR confidence only if the engine provides it. Track native and OCR provenance to prevent duplicate paragraphs. Do not drop text solely because OCR confidence is low.

**Evaluate:** Compare reviewed OCR lines to manual transcriptions. Report character error rate as edit distance divided by reference characters, plus exact matches for important numbers and units. Report the number of reviewed lines. Leave metrics unavailable for an empty reference set.

**Accept:** All selected native paragraphs remain readable and ordered. All 20 annexure pages receive a recorded disposition during the full run. Every critical numeric mismatch is corrected against the source or explicitly queued for review. No silent blank successes.

## 2.4 — Reconstruct tables

1. Try the configured native table parser when words and coordinates are usable.
2. For scans, combine the existing table structure output with recognized text and locations.
3. Preserve multi-level headers, merged cells, row labels, column labels, unit, reporting period, title and notes. Keep raw strings alongside parsed values.
4. Retain both table and cell boxes where available. If only the table is located, label the precision as table-level.
5. Link continued tables only when the title, columns and units support the match. Keep each cell tied to its actual physical page.

**Evaluate:** Score reviewed cells on the complete tuple of row, column, value, qualifier and unit. A correct number from the wrong column fails.

**Accept:** Both sample table checks below pass. No guessed headers, fabricated cell coordinates or unsupported joins. Save ambiguous cells as unresolved with their original crop.

## 2.5 — Extract visual observations

Crop the entire chart with title, axes, legend, labels and source notes. Use the configured chart parser first. Use an existing local visual fallback only if labels, series or spatial relationships remain uncertain.

- Keep separate records for series, period, entity, value and unit. Preserve the distinction between an all-India line and regional bars.
- Store the value type as exact_label, estimate, range or unresolved. A bar height or colour range cannot establish an exact value.
- For maps, preserve named areas, legend colours and intervals. Record unreadable regions for review.
- On disagreement, inspect a higher-resolution crop once. Retain both candidate readings if still unresolved. An extraction disagreement is distinct from a disagreement between published reports.

**Evaluate:** Compare the complete chart ID, series, period, numeric string and unit to the source. Track missing labels, decimal errors and series swaps separately.

**Accept:** Both sample chart questions have the correct source associations. Unsupported readings remain unresolved and cannot enter the verified fact set. Never promote a model confidence score to proof of correctness.

## 2.6 — Save evidence and recover safely

Each record must carry a stable evidence ID, document ID, original filename, physical page, region ID, content type, source location, raw content, extraction method and verification status. Link child observations to their parent region. Preserve source hashes and run provenance through the manifest.

Example schema fragment showing an unresolved observation. Null coordinates are intentional here. Do not hardcode sample records.

~~~json
{
  "evidence_id": "example-p0006-r02-cell04",
  "document_id": "example",
  "filename": "example.pdf",
  "pdf_page": 6,
  "printed_page": null,
  "region_id": "r02",
  "type": "table_cell",
  "raw_text": null,
  "row_header": null,
  "column_header": null,
  "value": null,
  "unit": null,
  "qualifier": null,
  "bbox": null,
  "bbox_space": "pdf_points_top_left",
  "location_precision": "page",
  "crop_path": "pages/example/0006/r02.png",
  "method": "ocr",
  "verification_status": "needs_review",
  "reason": "unreadable_cell"
}
~~~

Use page states complete, needs_review, failed and skipped_blank. Only skip a confirmed blank page with a recorded reason. Evidence states should distinguish extracted, verified and needs_review.

Write page outputs to temporary files, validate them, then commit a completion marker last. Resume only when source, configuration, model and schema fingerprints match and committed files still validate. Rebuild the aggregate JSONL files from committed records in deterministic order. Use one writer for shared outputs. Never append duplicates on retry.

**Evaluate:** Simulate interruption, incomplete writes, changed input, corrupt checkpoints, a missing model and a second identical run.

**Accept:** No duplicate evidence IDs, missing crop references, orphaned records or unreported exceptions. A compatible restart skips successful pages and retries only eligible incomplete work. A changed source invalidates the affected entries.

## 2.7 — Independent evaluation and Phase 3 gate

Keep the following answer checks in evaluation fixtures only. Never use them in detection, extraction, prompts or retrieval. Reuse existing sample results when compatible. If a previous five-page sample used different pages, check these missing cases separately.

| Source file | Physical page | Required observation |
|---|---:|---|
| es2024-25_money_prices_ORGANIZER-MODIFIED.pdf | 54 | Two separate charts. IV.12, India, onion, 2021–22, 31.7 million tonnes. IV.13, India, tomato, 2023–24, 21.3 million tonnes. Printed page 126. |
| annexure_scanned.pdf | 6 | Table 4.6. For the 535 mm non-bituminous provision, Department executed is 360 mm (Existing). Printed page 95. |
| cag_report08_vivad_se_vishwas_p1-150.pdf | 98 | Table 6.1. Amount locked under appeal on 31 January 2020 is ₹10,08,558 crore. Printed page 82. |
| es2023-24_state_economy_external.pdf | 61 | Preserve the FY23 India–Mauritius trade total of USD 554.5 million and its surrounding sentence. |
| kerala_budget_speech_2026-27.pdf | 120 | Preserve ₹32 crore for Registration and ₹95.85 crore for Revenue as separate facts. Do not calculate their sum during extraction. |

For a fresh run, pass the sample before scaling. For an existing full run, inspect completed outputs without disrupting the worker. Revisit failures after it finishes. Add independent reviewed pages before claiming general accuracy.

| Final check | Acceptance criterion |
|---|---|
| Source accounting | Every inventoried page has exactly one terminal status. State totals sum to the input count. |
| Extraction quality | All five sample page checks pass. Report per-type results and denominators separately. |
| Highlight readiness | Verify overlays for both charts and both tables. Every verified sample has at least a correct region box. Report finer cell or label coverage separately. |
| Unresolved evidence | No unresolved critical sample or failed page for a full pass. List all remaining noncritical review items separately. |
| Reproducibility | Resume tests pass and unchanged inputs yield stable IDs and equivalent normalized outputs. |
| Performance | Record wall time, median and P95 page latency by route, peak RAM and GPU memory when measurable. Missing measurements remain unavailable. |

Write PASS, FAIL or PENDING for every check. Report sample success separately from corpus coverage. A process exit code or passing unit tests alone cannot establish extraction accuracy. If any required check is unverified, mark the handoff pending. Pass validated evidence, original paths, region links, coordinates and review flags to Phase 3 without altering source files.

## Python implementation standard

Use small, typed functions. Keep model loading outside page loops and isolate model-specific code behind adapters. Keep I/O separate from parsing and validation. Use pathlib, explicit exceptions and structured logs with run ID, document, page, region, stage and elapsed time. Do not log full report text or secrets. Use isolated processes for concurrent PDFium work. Bound worker queues and release page images after use.

A reusable example for validating canonical source boxes after coordinate conversion:

~~~python
from math import isfinite

Box = tuple[float, float, float, float]


def validate_page_box(box: Box, width: float, height: float) -> Box:
    """Validate a top-left PDF box without silently changing its location."""
    x0, y0, x1, y1 = box
    if not all(isfinite(v) for v in (*box, width, height)):
        raise ValueError("Coordinates and page dimensions must be finite")
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("Bounding box is empty or outside the page")
    return box
~~~

Catch geometry errors at the region boundary. Preserve the original transform and invalid coordinates for debugging in a separate error record. Do not silently clip a bad box or discard the entire document.

## Antigravity prompts

Attach this file to Antigravity. Use the prompts in order. They are implementation instructions, not claims that these checks have already passed.

### Prompt A — Audit the current work safely

~~~text
Act as the senior Python engineer for Phase 2. Read this complete guide, repository instructions, README, dependency locks, source tree, Phase 1 inventories, existing extraction code, tests, run manifests, logs and checkpoints. Work locally. First perform a read-only audit.

Check whether task-140 or another extraction worker is actually live. Use process and log evidence. Distinguish active, completed, failed and unknown. Do not assume a stale log means a crash. If active, report the latest committed page, progress, recent errors, active models and output paths. Do not kill, restart, patch, reinstall dependencies, launch competing jobs or modify live artifacts. If you cannot see the original machine, mark status unknown and explain what is missing.

Map existing modules and outputs to stages 2.1–2.7. Identify which gates already pass, which are unverified and which implementation gaps remain. Report the smallest changes needed. Preserve existing models and completed work. Do not start Phase 3.
~~~

### Prompt B — Implement missing extraction stages and test the sample

~~~text
Use this guide and the audit findings. Work only in an idle workspace or an isolated copy with separate output paths. Keep the original PDFs and existing successful runs untouched. Reuse the existing CLI and functions. Do not build a duplicate pipeline or change model defaults without approval.

Implement missing Phase 2 capabilities in stage order. Prefer functions named validate_inputs, inspect_run, render_page, detect_regions, map_box_to_page, extract_native_text, recognize_scan, reconstruct_table, parse_chart, reconcile_evidence, validate_page_box, commit_page and evaluate_run, adapting to existing naming. Keep one responsibility per function, typed inputs and outputs, small readable control flow and short docstrings. Explain non-obvious coordinate math and failure handling. No giant scripts, empty stubs, fictitious APIs or hardcoded answers.

Inspect installed package versions and real adapter signatures. Preserve configured PaddleOCR, PP-StructureV3 and PP-Chart2Table paths or the configured Heron and PaddleOCR-VL path. Do not run two complete stacks on every page. If a dependency is unavailable, report it and continue independent checks. Do not download large models or silently substitute another model.

Develop and run tests after each stage. Cover mixed pages, image-only scans, nested tables, two charts on one page, incorrect decimal placement, wrong series, missing units, rotated pages, cropped coordinates, empty regions, malformed files, missing models, out-of-memory failures and interrupted writes. Mock model adapters in unit tests. Label real model smoke tests separately. Keep practice answers outside all extraction logic.

Run the five-page evaluation in a separate sample directory or validate matching existing artifacts. Save overlay images and inspect them. If visual inspection is unavailable, record PENDING. Report actual commands, versions, test results, measured times, failures and sample metrics. Fix demonstrated code defects and rerun affected tests. Avoid full-corpus execution until the sample passes. Stop at the Phase 2 sample report.
~~~

### Prompt C — Resume, evaluate and hand off

~~~text
Complete Phase 2 only. Follow the current-run safeguards in Prompt A. If an existing full job is still active, inspect its committed output read-only and do not launch another job. If it completed, evaluate its outputs before deciding what needs reprocessing. If idle and the sample passed, use the existing CLI to process or resume eligible pages from validated checkpoints. Never overwrite a previous run with a changed model or configuration.

Use bounded CPU workers, a single writer and one initial GPU crop at a time. On memory failure release resources, reduce batch size where possible and allow at most one bounded retry. Record changes, preserve original evidence and report unresolved failures. Do not turn infrastructure errors into blank pages.

Generate the stage-by-stage quality report described in this guide. Confirm page counts, unique identifiers, valid paths, verified source boxes, OCR and numeric checks, table header relationships, chart series, memory and latency. Report counts by document and content type. Separate measured metrics from pending work. Never report accuracy without ground truth.

Update README with the exact working commands for sample, full run, resume, evaluation and tests. Return files changed, actual commands, artifacts, gate results, unresolved issues and Phase 3 readiness. Do not create chunks, embeddings, indexes, database tables or an agent. Stop after the Phase 2 handoff.
~~~
