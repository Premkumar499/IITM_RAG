# Phase 1 of 8 — Dataset inspection and profiling pipeline

**CIT PS03 · Multimodal RAG · Antigravity implementation guide**

**Goal:** Account for every source page, identify the evidence it may contain, and tell Phase 2 which extraction methods to try. Keep the original PDFs untouched. Store the inspection results in local files.

**Pipeline order**

1. Review existing code and outputs.
2. Discover and identify the source PDFs.
3. Inspect each physical page.
4. Flag content types and uncertain pages.
5. Assign extraction routes.
6. Save local inventories.
7. Evaluate coverage, routing and reproducibility.
8. Hand off the results to Phase 2.

The previous inspection reportedly covered 10 PDFs and 1,020 pages. Treat these as reference counts for the supplied dataset. Recheck the local files before reporting a pass. Reuse existing valid work.

## Step 1 — Review the project

**Evaluate:** Check the active environment, baseline tests, existing output schemas and any worker consuming the inventories.

**Accept:** Record the baseline and identify the actual input and output paths. Keep working modules and Phase 2 assets intact. Use a separate staging directory for every validation run. Do not replace live inventories.

Open the repository in Antigravity. Read the README, dependency file, inspector, tests and previous inventories. Run the existing tests first. Identify missing fields or checks before editing anything.

An earlier inspection used Python 3.13.7, pypdfium2 5.16.0 and pytest 8.2.2 on a different machine. These are reference versions only. Verify the active environment. Preserve working dependencies. Use Python standard library modules and pypdfium2 for inspection. No model download, Groq key or database is required.

### Suggested folder structure

Keep existing equivalents and paths where they already work. The paths below are defaults for missing files.

~~~
project/
  Data/                             Original PDFs, read only
  src/
    __init__.py
    inspection/
      __init__.py
      pdf_inspector.py              Entry point and page inspection
      routing.py                    Pure rules for extraction routes
      evaluation.py                 Inventory checks and evaluation
  tests/
    test_pdf_inspector.py
    test_routing.py
  artifacts/
    inspection/
      document_inventory.json
      page_inventory.jsonl
      inspection_summary.json
      review_queue.jsonl
      evaluation.json
  requirements.txt
  README.md
~~~

Keep the existing inspector as the entry point. Split out routing and evaluation only if this improves readability. Do not build two inspection pipelines.

## Step 2 — Discover and identify PDFs

**Evaluate:** Reconcile each discovered relative path with exactly one document record. Compare before/after hashes.

**Accept:** All 10 original PDFs open and have positive page counts. No skipped source or duplicate document ID. Identical bytes under different names are reported without losing either citation path.

- Scan the configured input directory recursively for PDF files, case-insensitively, in deterministic relative-path order.
- Exclude practice questions, answers, notes and generated artifacts. Never copy or modify source PDFs.
- Record each original filename, relative path, byte size and streaming SHA-256 digest. Use the digest to detect duplicate content. Keep every original path for citations.
- Derive a stable document ID from the relative path and track the digest separately for changes. Use one record per source path.
- Open each PDF independently. Record page count, status and readable errors for corrupt or locked files. Continue with other documents. Do not treat a failed file as a zero-page success.

## Step 3 — Inspect each page

**Evaluate:** Compare expected page numbers per file against the actual set, checking duplicates before conversion to a set.

**Accept:** All 1,020 expected pages are inspected exactly once, with no errors. Physical page equals index plus one. Successful pages have finite positive dimensions and a known coordinate convention. A recorded failure contributes to accounting but does not count as success.

Use PDFium to inspect one page at a time. Release page and text handles promptly. Avoid keeping full-resolution images for the entire corpus in RAM.

| Signal | What to record |
|---|---|
| Location | document ID, exact filename, zero-based page index and one-based physical PDF page |
| Printed label | Optional printed page label when confidently detected, otherwise null |
| Geometry | Page width and height in PDF points, rotation, coordinate convention |
| Native text | Stripped character count, signs of broken text, optional short preview for review |
| Visual evidence | Image and vector-object signals where available, estimated page coverage if reliable |
| Structure | Candidate chart/table identifiers, captions and aligned numeric columns |
| Quality | Inspection status, reason codes, uncertainty and follow-up checks |

Always use physical PDF page numbers in citations. For example, Economic Survey PDF page 54 displays printed page 126. Never infer a constant offset across reports.

Preserve geometry for highlighting later. Use a documented top-left page coordinate system in PDF points, or preserve the existing documented convention. Record transformations before combining different coordinate systems. Leave unavailable boxes null. Never invent coordinates.

## Step 4 — Flag content types

**Evaluate:** Test the 49/50 character boundary, broken text, vector-only graphics, scanned pages and caption references in prose.

**Accept:** All classification fixtures pass. Preserve multiple candidates for mixed pages. Unknown signals stay unknown. No page is discarded because of character count alone.

Use separate fields for the page's text source and its content. A digital page may include both native text and two image-based charts.

| Observed signal | Candidate interpretation | What remains uncertain |
|---|---|---|
| Usable native text | Digital text | Images may contain extra facts |
| Large raster image and little useful native text | Likely scan | OCR must establish readability |
| Text plus image or substantial vector graphics | Possible mixed page | Inspect the visual regions |
| Chart or figure caption | Possible chart or figure | Caption may be a reference in prose |
| Table caption, repeated columns or grid lines | Possible table | Cell boundaries need extraction |
| Very little text and no obvious visual signal | Blank, divider or unresolved page | Review before skipping |

Use fewer than 50 stripped native characters as an initial **low-text flag** to compare with the earlier inspection. This is not a scan classifier. Preserve raw counts and the configured threshold. Missing signals are unknown, not automatically false. Avoid calling every image a chart or every numeric paragraph a table.

## Step 5 — Assign routes for Phase 2

**Evaluate:** Compare routes and reasons on the four review pages in Step 7 and the synthetic test set.

**Accept:** Every inspected page includes layout. No unknown route names. Every review item has a reason and a next action. The scanned sample reaches OCR and the mixed sample retains text and visual routes.

Use a small Python function that accepts page signals and returns a list of routes and reasons. Routes can coexist.

| Route | Trigger | Phase 2 action |
|---|---|---|
| native_text | Usable text layer | Extract text and coordinates with PDFium |
| layout | Every successfully inspected page in the baseline | Detect regions with Docling Heron ONNX |
| table | Table candidate | Try pdfplumber for digital tables, reconstruct scanned tables after OCR |
| visual | Figure, map, chart or uncertain visual region | Crop with OpenCV, use PaddleOCR-VL-1.6 for chart recognition, reserve Qwen3.5-4B for unresolved visual reasoning |
| ocr | Likely scan, image-based text or unreliable text layer | Run PaddleOCR-VL-1.6-0.9B on relevant crops or page |
| review | Ambiguous or missing signals | Preserve the page and explain the uncertainty |

Phase 1 records instructions only. Phase 2 can add routes when layout detection finds unseen figures or tables. Keep OCR, model inference, full extraction, chunking, embeddings, retrieval and generation outside this phase.

## Step 6 — Save local artifacts

**Evaluate:** Reload all outputs and reconcile totals, keys and run IDs. Simulate interruption before publishing the summary.

**Accept:** All files parse, every reference resolves, summaries match the underlying records and incomplete runs cannot replace a good run. Empty queues are valid empty JSONL files. Write the summary last as the completion marker.

| File | Required contents |
|---|---|
| document_inventory.json | Source paths, IDs, hashes, sizes, page counts, duplicate groups and failures |
| page_inventory.jsonl | One record per known physical page, including page-level failures |
| inspection_summary.json | Per-document and total counts, route counts, low-text counts, errors, run configuration and elapsed time |
| review_queue.jsonl | Page IDs, unresolved checks, reason codes and recommended follow-up |
| evaluation.json | Check names, expected and observed values, pass/fail/pending status, evidence and failures |

Write UTF-8 JSON using temporary files and atomic replacement. On rerun replace results rather than appending duplicates. Record a common run ID so partial runs cannot silently mix outputs. Keep failed inspections visible. Route counts can sum to more than the page count.

Example page-record excerpt for a known mixed page. This illustrates routing and is not a measured result from the current run.

~~~json
{
  "filename": "es2024-25_money_prices_ORGANIZER-MODIFIED.pdf",
  "page_index": 53,
  "pdf_page": 54,
  "printed_page": "126",
  "content_candidates": ["text", "chart"],
  "candidate_identifiers": ["IV.12", "IV.13"],
  "routes": ["native_text", "layout", "visual"],
  "reason_codes": ["native_text_present", "chart_caption_detected"],
  "pending_checks": ["confirm_chart_regions"],
  "status": "inspected"
}
~~~

## Step 7 — Evaluate before moving on

**Evaluate:** Execute tests, check the four review pages and compare two independent runs using identical configuration.

**Accept:** Every mandatory gate passes. Record failed checks with actual evidence. A missing mandatory check is PENDING, never PASS.

### Automated acceptance checks

| Check | Pass condition |
|---|---|
| Dataset coverage | For the original snapshot, 10 discovered PDFs, 10 opened, 1,020 pages. Explain any mismatch and verify the source version. |
| Page integrity | Unique document ID and physical page pairs. Every expected page appears exactly once, including failed pages. |
| Metadata | Valid positive dimensions for successful pages, correct index conversion and a known parent document |
| Routing | Every inspected page has at least one route. Uncertain pages carry a reason and follow-up action. |
| Error handling | No hidden failures. Corrupt and locked input tests produce explicit failure records. |
| Reproducibility | Two runs with identical inputs and settings produce the same IDs, counts and routes, ignoring timing and run IDs. |
| Source integrity | Original file hashes match before and after inspection. No practice records enter the inventories. |

Previous exploration found 74 low-text pages, 204 pages matching chart-heading patterns and 110 matching table-heading patterns. These are diagnostics from an earlier parser. They are neither ground truth nor fixed pass thresholds.

### Manual checks on the provided reports

| PDF | Physical page | Inspect |
|---|---:|---|
| es2024-25_money_prices_ORGANIZER-MODIFIED.pdf | 54 | Native text plus two chart candidates IV.12 and IV.13. Confirm visual routing. |
| annexure_scanned.pdf | 6 | Image-only page with a table. Confirm OCR and layout routing, defer cell recognition. |
| cag_report08_vivad_se_vishwas_p1-150.pdf | 98 | Table 6.1. Confirm a table or explicitly flagged layout review route. |
| es2023-24_state_economy_external.pdf | 61 | Check usable native text and the correct physical page. |

Review these four cases and additional pages covering low text, mixed layouts, charts, tables and ordinary prose. Keep the review labels separate from routing code. Never hardcode filenames or page numbers into the classifier.

For each reviewed content type, report precision = correct flags / all flags and recall = correct flags / all actual cases. Report sample size. Use pending when ground truth is unavailable and N/A for a zero denominator. Do not claim full-corpus classification accuracy from a few examples.

**Phase 1 gate:** Pass when source coverage, integrity, routing, repeatability and the required spot checks are verified. If a spot check is missing, mark it pending. Record OCR-dependent checks as Phase 2 work. Failed or unexplained missing pages block a complete pass.

## Step 8 — Handoff

**Evaluate:** Dry-read the staged outputs with the existing Phase 2 input contract. No model execution is required.

**Accept:** All IDs and source paths resolve. No required field is missing. Report incompatible fields before publication. Do not restart Phase 2 or change an active run.

**Compatibility:** Preserve the current PP-StructureV3, PaddleOCR and PP-Chart2Table configuration if already running. The model references here describe future routing options. Do not replace working models during inspection.

**Next pipeline, for planning only:** PDFium rendering → Docling Heron ONNX layout detection → region cropping → native text or table extraction where reliable, PaddleOCR-VL-1.6 for scans and chart regions → structured evidence with page coordinates.

The target GPU for Phase 2 is an RTX 4050 with 6 GB VRAM. Begin with one crop per batch. Measure peak VRAM and latency on the four review pages before scaling. Run Qwen3.5-4B separately only if complex visual reasoning is required. Model fit has not been verified. Phase 1 runs on CPU and should not load either model.

Give Phase 2 the document inventory, page inventory, review queue and original PDF paths. Phase 2 should begin by checking the unresolved OCR and layout cases. The later project continues through adaptive chunking, local multimodal indexing, Groq query decomposition, hybrid retrieval, evidence verification, PDF highlighting and final evaluation. Database migration and agent tools come later.

---

## Reusable Python examples

These are reference functions for integration into existing modules. Keep existing public names and compatible data contracts. Use explicit booleans for observed signals. Leave uncertain signals as None.

~~~python
from collections import Counter
from hashlib import sha256
from pathlib import Path


def hash_file(path: Path) -> str:
    """Read in bounded blocks so large reports do not fill memory."""
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def choose_routes(*, usable_text: bool | None, scan: bool | None,
                  table: bool | None, visual: bool | None,
                  image_text: bool | None = None) -> dict[str, str]:
    """Return routes with reasons for a successfully inspected page."""
    routes = {"layout": "baseline_layout_check"}
    if usable_text:
        routes["native_text"] = "usable_text_layer"
    if scan or image_text or usable_text is False:
        routes["ocr"] = "scan_or_image_text_or_unreliable_native_text"
    if table:
        routes["table"] = "table_candidate"
    if visual:
        routes["visual"] = "figure_candidate"
    if None in (usable_text, scan, table, visual, image_text):
        routes["review"] = "missing_signals"
    elif not any((usable_text, scan, table, visual, image_text)):
        routes["review"] = "possible_blank_or_unreadable"
    return routes


def check_page_numbers(expected: int, observed: list[int]) -> dict[str, list[int]]:
    """Detect omissions even when duplicates keep the total count unchanged."""
    if expected < 1:
        raise ValueError("Expected a positive page count")
    counts = Counter(observed)
    required = set(range(1, expected + 1))
    return {
        "missing": sorted(required - counts.keys()),
        "unexpected": sorted(counts.keys() - required),
        "duplicates": sorted(p for p, count in counts.items() if count > 1),
    }
~~~

Serialize route keys into the routes list and values into reason_codes. Preserve the mapping if supported. Use review flags for uncertainty rather than treating every route as a confirmed extraction task.

## Engineering and recovery checklist

| Failure or risk | Required behavior | Test evidence |
|---|---|---|
| Input directory missing or empty | Return a nonzero exit status and an actionable message | No false empty success |
| Malformed, locked or unreadable PDF | Record document failure and continue with independent files | Healthy files still inspected |
| Text layer missing | Distinguish an empty layer from an exception | OCR candidates retain their source |
| Unexpected page exception | Record document ID, page, operation and exception type. Release resources in finally blocks | Later pages still attempted |
| Duplicate or renamed input | Preserve citation paths and report content matches | Two paths, independent records |
| Rotated or cropped page | Preserve source geometry including rotation and crop offsets when available | No invented highlight coordinates |
| Write error or interrupted execution | Leave the last complete run intact and mark staging incomplete | Reload previous output successfully |
| Changed source during inspection | Invalidate affected results and report changed hashes | No mixed-version handoff |
| Incompatible downstream schema | Report missing fields and provide a migration plan | No silent breaking changes |

Keep logs concise. Record run ID, document ID, physical page, stage, exception category and elapsed time. Do not log full PDF text, private paths or secrets. Use process isolation if parallelizing PDFium. Start sequentially. Measure elapsed time and peak memory when available. Document unavailable measurements instead of estimating them.

## Evaluation record and handoff rule

~~~json
{
  "check": "physical_page_coverage",
  "expected": 1020,
  "observed": null,
  "status": "PENDING",
  "evidence": [],
  "next_action": "Compare each document's expected page range with the staged inventory"
}
~~~

This is an unexecuted example. Report overall FAIL if any mandatory check fails, otherwise PENDING if any mandatory check lacks evidence, otherwise PASS. Deferred OCR and layout checks belong to Phase 2 and do not block Phase 1 when routed correctly. Keep errors distinct from deferred checks.

## Antigravity prompts

Attach this guide. Run A first, B only for missing work, then C for independent verification.

### Prompt A — Read-only audit

~~~text
Audit Phase 1 of the CIT PS03 repository using this guide. Inspect source, tests, existing inventories, README, configuration and downstream readers. Identify any live extraction worker and which paths it reads. Report unknown if you cannot see its host. Do not modify files, install dependencies, launch a competing job or interrupt ongoing work. Map each of the eight stage gates to existing evidence. Return PASS, FAIL or PENDING, exact gaps and the smallest changes needed. If everything is present, proceed to verification rather than rebuilding.
~~~

### Prompt B — Implement missing inspection work

~~~text
Act as a senior Python data engineer. Implement or complete Phase 1 only of my CIT PS03 multimodal RAG project: dataset inspection, profiling, extraction routing and evaluation.

First inspect the repository, Data/ directory, README, dependency files, current inspection modules, tests and generated inventories. Run existing tests in isolation using temporary output paths and report the baseline. Reuse the working inspector. If Phase 1 already exists, implement only the missing checks. Do not overwrite unrelated work or duplicate data.

Use local files only. Use pypdfium2, Python standard library and pytest. Preserve compatible installed versions. Do not install OCR or LLM models, call external APIs, add a database or implement later RAG phases.

Work in this order:
1. Find PDFs in stable relative-path order. Record hashes, stable IDs, exact names, duplicate groups, sizes, page counts and open failures.
2. Inspect each page independently. Record physical page number starting at 1, page index starting at 0, optional printed label, dimensions, rotation, text length, text quality, available raster/vector signals, caption identifiers and inspection errors. Release page resources promptly.
3. Flag page source and multiple possible content types separately. Use short text as a warning only. Distinguish scans, possible blanks and mixed pages. Record uncertainty. Never fabricate missing coordinates, classifications or confidence scores.
4. Assign native_text, layout, table, visual, ocr and review routes using understandable rules. Support multiple routes per page. Send every inspected page to layout in the baseline. Record reasons. OCR and layout verification remain pending for Phase 2.
5. Save document_inventory.json, page_inventory.jsonl, inspection_summary.json, review_queue.jsonl and evaluation.json. Preserve existing public paths and schemas. Write validation outputs into separate staging directories. Ensure reruns are safe and deterministic.
6. Validate all acceptance checks from this guide. Test the original dataset with 10 PDFs and 1,020 pages as reference counts. Derive observed counts from the actual files. Do not force matches. Keep practice_questions.jsonl and practice_answers.jsonl outside processing.
7. Run tests and the full inspection twice. Compare stable fields. Review the four example pages in the guide if visual inspection is available. Mark unavailable checks pending. Do not claim a pass without evidence.

Write readable, professional Python. Use small typed functions with a single responsibility, descriptive names, short docstrings, pathlib, explicit exceptions, structured logging and configuration for thresholds. Keep I/O separate from classification rules. Avoid unnecessary classes, frameworks and abstractions.

Suggested functions, adapting names to existing code:
discover_pdfs(input_dir), hash_file(path), inspect_document(path), inspect_page(page, page_index), collect_page_signals(page), classify_content(signals), choose_routes(signals), build_summary(records), validate_inventory(documents, pages), write_artifacts(results, output_dir) and main().

Keep pdf_inspector.py as the entry point if it already exists. Put pure routing logic in routing.py and quality checks in evaluation.py when helpful. Add tests for normal text, image-only scans, mixed chart pages, digital and scanned tables, blank pages, misleading captions, duplicate PDFs, malformed files, page-number mapping, output consistency and repeated runs. Use synthetic test inputs or fixtures, never change original reports.

Provide one documented command to inspect the dataset, one to run tests and one to evaluate or explain how evaluation runs automatically. Update README with actual commands, output locations and field definitions. Execute the commands yourself when the repository and dataset are available.

At completion report:
- Existing work reused and files created or changed.
- Exact commands executed and real test results.
- PDF and page counts, failures, low-text pages, candidate types, routes and review queue totals.
- Time taken, reproducibility results and output paths.
- PASS, FAIL or PENDING for each check.
- Remaining OCR or layout checks for Phase 2.

Stop after the Phase 1 report. Do not implement Phase 2.
~~~
### Prompt C — Independent evaluation and release decision

~~~text
Validate Phase 1 only. Run the existing and new pytest suites in isolation. Generate two inventories in separate staging directories using identical settings. Independently reopen the original PDFs to verify page counts and source hashes. Compare stable fields, ignoring only volatile timestamps, run IDs and timings. Check every acceptance criterion and all four manual examples. Never read the answer key to populate an inventory or hardcode expected classifications.

Report exact commands, environment, files changed, artifact locations, tests passed/failed/skipped, document and page totals, route counts, per-document gaps, uncertain pages, measured runtime and memory where available. For every stage include expected, observed, evidence path, PASS/FAIL/PENDING and corrective action. Do not claim visual review when unavailable. Confirm that the Phase 2 reader can consume the result without running extraction. Do not alter live artifacts or model settings. Stop after the handoff report.
~~~

