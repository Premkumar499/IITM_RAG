"""Stage 2.7: Independent Phase 2 evaluation (IoU, CER, table tuples, chart series, overlays)."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.extraction.geometry import Box, compute_iou
from src.extraction.layout import render_page
from src.extraction.storage import atomic_write_text


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def compute_cer(reference: str, hypothesis: str) -> float | None:
    """Compute Character Error Rate = edit_distance / len(reference); None if reference is empty."""
    if not reference:
        return None
    n, m = len(reference), len(hypothesis)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        rc = reference[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rc == hypothesis[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return round(prev[m] / n, 4)


def _normalize_detector_class(label: str) -> str:
    norm = label.strip().lower()
    if norm in {"chart", "figure", "picture"}:
        return "picture"
    return norm


def evaluate_detection_iou(
    predicted_regions: Sequence[Mapping[str, Any]],
    ground_truth_regions: Sequence[Mapping[str, Any]],
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """One-to-one greedy matching by normalized class at IoU >= threshold."""
    if not ground_truth_regions:
        return {"recall": None, "precision": None, "matched": 0, "gt_count": 0, "pred_count": len(predicted_regions), "status": "PENDING"}

    used_pred: set[int] = set()
    matched = 0
    for gt in ground_truth_regions:
        gt_cls = _normalize_detector_class(str(gt["label"]))
        gt_box: Box = tuple(float(v) for v in gt["bbox"])  # type: ignore[assignment]
        best_idx = -1
        best_iou = 0.0
        for idx, pred in enumerate(predicted_regions):
            if idx in used_pred:
                continue
            if _normalize_detector_class(str(pred.get("label") or "")) != gt_cls:
                continue
            pbox: Box = tuple(float(v) for v in pred["bbox"])  # type: ignore[assignment]
            iou = compute_iou(gt_box, pbox)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0:
            used_pred.add(best_idx)
            matched += 1

    recall = round(matched / len(ground_truth_regions), 4)
    precision = round(matched / len(predicted_regions), 4) if predicted_regions else None
    return {
        "recall": recall,
        "precision": precision,
        "matched": matched,
        "gt_count": len(ground_truth_regions),
        "pred_count": len(predicted_regions),
        "iou_threshold": iou_threshold,
        "status": "PASS" if matched == len(ground_truth_regions) else "FAIL",
    }


def _norm_str(val: Any) -> str:
    return " ".join(str(val or "").strip().lower().split())


def evaluate_table_cells(
    predicted_cells: Sequence[Mapping[str, Any]],
    ground_truth_cells: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score cells on complete tuple (row_header, column_header, value, qualifier, unit)."""
    if not ground_truth_cells:
        return {"matched": 0, "total": 0, "accuracy": None, "status": "PENDING"}

    pred_tuples = {
        (
            _norm_str(c.get("row_header")),
            _norm_str(c.get("column_header")),
            _norm_str(c.get("raw_text") if c.get("value") is None else c.get("value")),
            _norm_str(c.get("qualifier")),
            _norm_str(c.get("unit")),
        )
        for c in predicted_cells
    }
    pred_raw_tuples = {
        (
            _norm_str(c.get("row_header")),
            _norm_str(c.get("column_header")),
            _norm_str(c.get("raw_text")),
            _norm_str(c.get("qualifier")),
            _norm_str(c.get("unit")),
        )
        for c in predicted_cells
    }

    matched = 0
    misses: list[dict[str, Any]] = []
    for gt in ground_truth_cells:
        gt_tuple = (
            _norm_str(gt.get("row_header")),
            _norm_str(gt.get("column_header")),
            _norm_str(gt.get("value")),
            _norm_str(gt.get("qualifier")),
            _norm_str(gt.get("unit")),
        )
        if gt_tuple in pred_tuples or gt_tuple in pred_raw_tuples:
            matched += 1
        else:
            misses.append(dict(gt))

    return {
        "matched": matched,
        "total": len(ground_truth_cells),
        "accuracy": round(matched / len(ground_truth_cells), 4),
        "misses": misses,
        "status": "PASS" if matched == len(ground_truth_cells) else "FAIL",
    }


def evaluate_chart_observations(
    predicted_obs: Sequence[Mapping[str, Any]],
    ground_truth_obs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare chart ID, series, period, numeric value, and unit; track failure modes separately."""
    if not ground_truth_obs:
        return {"matched": 0, "total": 0, "status": "PENDING"}

    matched = 0
    missing_labels = 0
    decimal_errors = 0
    series_swaps = 0

    for gt in ground_truth_obs:
        gt_id = _norm_str(gt.get("chart_id"))
        gt_series = _norm_str(gt.get("series"))
        gt_period = _norm_str(gt.get("period"))
        gt_val = _norm_str(gt.get("value"))
        gt_unit = _norm_str(gt.get("unit"))

        exact = False
        same_context_wrong_val = False
        same_val_wrong_series = False

        for pred in predicted_obs:
            if pred.get("verification_status") == "needs_review" or pred.get("value_type") == "unresolved":
                continue
            p_id = _norm_str(pred.get("chart_id"))
            p_series = _norm_str(pred.get("series"))
            p_period = _norm_str(pred.get("period"))
            p_val = _norm_str(pred.get("value"))
            p_unit = _norm_str(pred.get("unit"))

            if (p_id, p_series, p_period, p_val, p_unit) == (gt_id, gt_series, gt_period, gt_val, gt_unit):
                exact = True
                break
            if (p_id, p_series, p_period) == (gt_id, gt_series, gt_period):
                same_context_wrong_val = True
            elif p_id == gt_id and p_period == gt_period and p_val == gt_val:
                same_val_wrong_series = True

        if exact:
            matched += 1
        elif same_context_wrong_val:
            decimal_errors += 1
        elif same_val_wrong_series:
            series_swaps += 1
        else:
            missing_labels += 1

    return {
        "matched": matched,
        "total": len(ground_truth_obs),
        "missing_labels": missing_labels,
        "decimal_errors": decimal_errors,
        "series_swaps": series_swaps,
        "status": "PASS" if matched == len(ground_truth_obs) else "FAIL",
    }


def render_overlay_image(
    pdf_path: Path,
    page_index: int,
    regions: Sequence[Mapping[str, Any]],
    output_path: Path,
    dpi: int = 150,
) -> Path | None:
    """Render sampled page and draw region boxes into overlays/ when PIL.ImageDraw is available."""
    try:
        from PIL import ImageDraw
    except ImportError:
        return None

    rendered = render_page(pdf_path, page_index, dpi=dpi)
    try:
        img = rendered.image.copy()
        draw = ImageDraw.Draw(img)
        sx, sy = rendered.transform.scale_x, rendered.transform.scale_y
        for region in regions:
            bbox = region.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x0, y0, x1, y1 = (bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy)
            draw.rectangle([x0, y0, x1, y1], outline=(220, 38, 38), width=3)
            label = f"{region.get('region_id', '')}:{region.get('label', '')}"
            draw.text((x0 + 4, max(0.0, y0 - 14)), label, fill=(220, 38, 38))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(output_path)
        return output_path
    finally:
        rendered.close()


def _percentile(sorted_vals: Sequence[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    idx = (len(sorted_vals) - 1) * pct
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return round(sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac, 2)


def evaluate_run(
    run_dir: Path,
    fixtures_path: Path | None = None,
) -> dict[str, Any]:
    """Run independent Stage 2.7 checks and write evaluation.json and evaluation.md."""
    root = Path(run_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    page_statuses = _read_jsonl(root / "page_status.jsonl")
    evidence_rows = _read_jsonl(root / "evidence.jsonl")
    review_rows = _read_jsonl(root / "review_queue.jsonl")
    error_rows = _read_jsonl(root / "errors.jsonl")

    expected_pages = int(manifest.get("expected_page_count") or 0)
    state_counts = Counter(str(row.get("status")) for row in page_statuses)

    # 1. Source accounting
    accounting_ok = len(page_statuses) == expected_pages and sum(state_counts.values()) == expected_pages
    source_accounting = {
        "check": "source_accounting",
        "status": "PASS" if accounting_ok else "FAIL",
        "expected_pages": expected_pages,
        "observed_pages": len(page_statuses),
        "state_counts": dict(sorted(state_counts.items())),
    }

    # 2. Sample extraction quality checks (from external fixture only, never hardcoded in extraction)
    sample_check_details: list[dict[str, Any]] = []
    if fixtures_path is not None and Path(fixtures_path).exists():
        fixtures = json.loads(Path(fixtures_path).read_text(encoding="utf-8"))
        evidence_by_page: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        for ev in evidence_rows:
            evidence_by_page[(str(ev["filename"]), int(ev["pdf_page"]))].append(ev)

        for case in fixtures.get("sample_cases") or []:
            fname = str(case["filename"])
            pnum = int(case["pdf_page"])
            page_evs = evidence_by_page.get((fname, pnum), [])
            if not page_evs:
                sample_check_details.append(
                    {"filename": fname, "pdf_page": pnum, "status": "PENDING", "reason": "page_not_in_run"}
                )
                continue
            case_type = case.get("check_type")
            if case_type == "chart":
                res = evaluate_chart_observations(page_evs, case.get("expected_observations") or [])
            elif case_type == "table":
                res = evaluate_table_cells(page_evs, case.get("expected_cells") or [])
            else:
                joined_text = "\n".join(str(e.get("raw_text") or "") for e in page_evs)
                required_substrings = list(case.get("required_substrings") or [])
                missing_subs = [s for s in required_substrings if s not in joined_text]
                res = {
                    "matched": len(required_substrings) - len(missing_subs),
                    "total": len(required_substrings),
                    "missing_substrings": missing_subs,
                    "status": "PASS" if not missing_subs else "FAIL",
                }
            sample_check_details.append({"filename": fname, "pdf_page": pnum, **res})

        statuses = {c["status"] for c in sample_check_details}
        if "FAIL" in statuses:
            eq_status = "FAIL"
        elif statuses == {"PASS"}:
            eq_status = "PASS"
        else:
            eq_status = "PENDING"
    else:
        eq_status = "PENDING"

    extraction_quality = {
        "check": "extraction_quality",
        "status": eq_status,
        "cases": sample_check_details,
    }

    # 3. Highlight readiness
    overlays_dir = root / "overlays"
    overlay_files = sorted(overlays_dir.glob("*.png")) if overlays_dir.exists() else []
    bad_boxes = [
        ev["evidence_id"]
        for ev in evidence_rows
        if ev.get("bbox") is not None and len(ev["bbox"]) != 4
    ]
    highlight_readiness = {
        "check": "highlight_readiness",
        "status": "FAIL" if bad_boxes else ("PASS" if overlay_files else "PENDING"),
        "overlay_count": len(overlay_files),
        "malformed_bbox_count": len(bad_boxes),
    }

    # 4. Unresolved evidence
    failed_pages = state_counts.get("failed", 0)
    unresolved_evidence = {
        "check": "unresolved_evidence",
        "status": "FAIL" if failed_pages > 0 else "PASS",
        "failed_pages": failed_pages,
        "needs_review_pages": state_counts.get("needs_review", 0),
        "review_queue_count": len(review_rows),
        "error_count": len(error_rows),
    }

    # 5. Performance metrics by route
    latencies_by_route: dict[str, list[float]] = defaultdict(list)
    peak_rss_vals: list[float] = []
    peak_vram_vals: list[float] = []
    for row in page_statuses:
        ms = row.get("elapsed_ms")
        if isinstance(ms, (int, float)):
            for route in row.get("routes") or []:
                latencies_by_route[str(route)].append(float(ms))
        if isinstance(row.get("peak_rss_mb"), (int, float)):
            peak_rss_vals.append(float(row["peak_rss_mb"]))
        if isinstance(row.get("peak_vram_mb"), (int, float)):
            peak_vram_vals.append(float(row["peak_vram_mb"]))

    route_latency_stats = {
        route: {
            "count": len(vals),
            "median_ms": round(statistics.median(sorted(vals)), 2),
            "p95_ms": _percentile(sorted(vals), 0.95),
        }
        for route, vals in sorted(latencies_by_route.items())
    }
    performance = {
        "check": "performance",
        "status": "PASS" if page_statuses else "PENDING",
        "route_latency_ms": route_latency_stats,
        "peak_rss_mb": max(peak_rss_vals) if peak_rss_vals else None,
        "peak_vram_mb": max(peak_vram_vals) if peak_vram_vals else None,
    }

    checks = [
        source_accounting,
        extraction_quality,
        highlight_readiness,
        unresolved_evidence,
        performance,
    ]
    counts = Counter(c["status"] for c in checks)
    overall = "FAIL" if counts["FAIL"] > 0 else ("PASS" if counts["PENDING"] == 0 else "PASS_WITH_PENDING")

    report = {
        "run_id": manifest.get("run_id"),
        "generated_at_utc": _utc_now_iso(),
        "overall_status": overall,
        "counts": {
            "pass": counts.get("PASS", 0),
            "fail": counts.get("FAIL", 0),
            "pending": counts.get("PENDING", 0),
        },
        "evidence_total": len(evidence_rows),
        "checks": checks,
    }

    atomic_write_text(root / "evaluation.json", json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    md_lines = [
        f"# Phase 2 Extraction Evaluation — `{report['run_id']}`",
        "",
        f"- **Overall status:** `{overall}`",
        f"- **Pages accounted:** {len(page_statuses)} / {expected_pages} (`{dict(sorted(state_counts.items()))}`)",
        f"- **Evidence records:** {len(evidence_rows)}",
        f"- **Review queue records:** {len(review_rows)}",
        "",
        "## Gate Results",
        "",
        "| Check | Status |",
        "|---|---|",
    ]
    for chk in checks:
        md_lines.append(f"| {chk['check']} | `{chk['status']}` |")
    atomic_write_text(root / "evaluation.md", "\n".join(md_lines) + "\n")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a Phase 2 extraction run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--fixtures",
        type=Path,
        default=Path("tests/fixtures/phase2_sample_ground_truth.json"),
    )
    args = parser.parse_args(argv)
    report = evaluate_run(args.run_dir, fixtures_path=args.fixtures)
    print(json.dumps(report["counts"], indent=2))
    return 1 if report["counts"]["fail"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
