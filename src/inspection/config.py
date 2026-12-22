"""Configuration and constants for the Phase 1 PDF inspection pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

COORDINATE_CONVENTION = "top_left_points"

DEFAULT_EXCLUDED_NAME_PATTERNS: tuple[str, ...] = (
    "practice_questions*",
    "practice_answers*",
    "*_notes*",
    "notes.*",
)

DEFAULT_EXCLUDED_DIRS: tuple[str, ...] = (
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    "artifacts",
    ".ipynb_checkpoints",
)


@dataclass(frozen=True)
class InspectionConfig:
    """Thresholds, exclusions, and I/O defaults for Phase 1 inspection."""

    input_dir: Path = Path("Data")
    output_dir: Path = Path("artifacts/inspection")
    low_text_char_threshold: int = 50
    scan_image_coverage_threshold: float = 0.55
    meaningful_image_coverage_threshold: float = 0.03
    substantial_vector_path_threshold: int = 25
    table_grid_path_threshold: int = 12
    min_aligned_numeric_rows_for_table: int = 3
    text_preview_max_chars: int = 160
    hash_chunk_size_bytes: int = 1024 * 1024
    expected_reference_pdfs: int | None = 10
    expected_reference_pages: int | None = 1020
    excluded_name_patterns: tuple[str, ...] = DEFAULT_EXCLUDED_NAME_PATTERNS
    excluded_dirs: tuple[str, ...] = DEFAULT_EXCLUDED_DIRS

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation of configuration."""
        return {
            "input_dir": str(self.input_dir),
            "output_dir": str(self.output_dir),
            "coordinate_convention": COORDINATE_CONVENTION,
            "low_text_char_threshold": self.low_text_char_threshold,
            "scan_image_coverage_threshold": self.scan_image_coverage_threshold,
            "meaningful_image_coverage_threshold": self.meaningful_image_coverage_threshold,
            "substantial_vector_path_threshold": self.substantial_vector_path_threshold,
            "table_grid_path_threshold": self.table_grid_path_threshold,
            "min_aligned_numeric_rows_for_table": self.min_aligned_numeric_rows_for_table,
            "text_preview_max_chars": self.text_preview_max_chars,
            "hash_chunk_size_bytes": self.hash_chunk_size_bytes,
            "expected_reference_pdfs": self.expected_reference_pdfs,
            "expected_reference_pages": self.expected_reference_pages,
            "excluded_name_patterns": list(self.excluded_name_patterns),
            "excluded_dirs": list(self.excluded_dirs),
        }
