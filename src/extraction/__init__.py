"""Phase 2 multimodal extraction package.

Kept lightweight at import time so CLI entry points (`python -m src.extraction.pipeline`,
`python -m src.extraction.evaluate`) do not trigger duplicate module warnings or model loads.
"""

from src.extraction.config import ExtractionConfig

__all__ = ["ExtractionConfig"]
