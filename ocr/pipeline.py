"""Public orchestration API; intentionally independent of FastAPI."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from .engines.base import OCRResult
from .engines.tesseract import TesseractEngine
import numpy as np
from .errors import OCRConfigurationError
from .postprocess import finalize_result
from .preprocess import PreprocessConfig, load_image, preprocess_image


def process_image(image_path: str | Path | np.ndarray, engine: str = "tesseract", **options: object) -> OCRResult:
    """Convert an image to a reviewable OCR draft. Raises typed OCR errors on failure."""
    config = options.get("preprocess_config")
    if config is not None and not isinstance(config, PreprocessConfig):
        raise OCRConfigurationError("preprocess_config must be a PreprocessConfig instance")
    
    if engine != "tesseract":
        raise OCRConfigurationError("The supported OCR engine is tesseract.")
    config = config or PreprocessConfig()
    source = load_image(image_path, config)
    backend = TesseractEngine(tesseract_cmd=options.get("tesseract_cmd"), tessdata_dir=options.get("tessdata_dir"))
    prepared = preprocess_image(source, config)
    result = backend.extract(prepared)
    corrections = options.get("corrections")
    if corrections is not None and not isinstance(corrections, Mapping):
        raise OCRConfigurationError("corrections must be a mapping of reviewed substitutions")
    threshold = options.get("low_confidence_threshold", 0.75)
    if not isinstance(threshold, (int, float)):
        raise OCRConfigurationError("low_confidence_threshold must be numeric")
    return finalize_result(result, corrections=corrections, low_confidence_threshold=float(threshold))
