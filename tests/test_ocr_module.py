from __future__ import annotations

import json
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from ocr.engines.base import OCRLine, OCRResult
from ocr.errors import NoTextDetectedError, OCRConfigurationError, OCRProcessingError
from ocr.pipeline import process_image
from ocr.postprocess import finalize_result
from ocr.preprocess import PreprocessConfig, load_image, preprocess_image


def test_preprocess_handles_rotated_noisy_page() -> None:
    page = np.full((500, 900, 3), 255, dtype=np.uint8)
    cv2.putText(page, "Malayalam OCR", (80, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
    rotation = cv2.getRotationMatrix2D((450, 250), 8, 1)
    page = cv2.warpAffine(page, rotation, (900, 500), borderValue=(255, 255, 255))
    noise = np.random.default_rng(1).normal(0, 12, page.shape).astype(np.int16)
    noisy = np.clip(page.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    result = preprocess_image(noisy, PreprocessConfig(min_dimension=500))
    assert result.shape == noisy.shape
    assert result.dtype == np.uint8
    assert len(np.unique(result)) <= 2  # adaptive binarization output


def test_unreadable_file_has_clear_error(tmp_path) -> None:
    bad = tmp_path / "not-an-image.png"
    bad.write_text("not an image", encoding="utf-8")
    with pytest.raises(OCRProcessingError, match="unreadable"):
        load_image(bad)


def test_unsupported_file_has_clear_error(tmp_path) -> None:
    unsupported = tmp_path / "page.pdf"
    unsupported.write_bytes(b"%PDF")
    with pytest.raises(OCRProcessingError, match="Unsupported"):
        load_image(unsupported)


def test_result_is_normalized_structured_json_and_flags_low_confidence() -> None:
    result = OCRResult(
        raw_text="e\u0301",
        lines=[OCRLine("e\u0301", confidence=0.40, bbox=(0, 0, 10, 10))],
        paragraphs=[],
        engine_used="fake",
    )
    finalized = finalize_result(result)
    payload = finalized.to_dict()
    assert payload["raw_text"] == "é"
    assert payload["lines"][0]["low_confidence"] is True
    assert "Low confidence on line 1" in payload["warnings"][0]
    assert json.loads(json.dumps(payload)) == payload


def test_no_text_error_is_typed() -> None:
    with pytest.raises(NoTextDetectedError):
        raise NoTextDetectedError("No text")

def test_native_pipeline_metadata_and_upload(monkeypatch, tmp_path):
    import pytesseract
    import sys
    from fastapi.testclient import TestClient
    from server import app
    from ocr.cli import main

    monkeypatch.setenv("TESSERACT_CMD", sys.executable)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    model = tmp_path / "directory with spaces"
    model.mkdir()
    (model / "mal.traineddata").touch()
    monkeypatch.setenv("TESSDATA_DIR", str(model))
    data = dict(text=["മരം", "പൂവ്"], block_num=[1, 1], par_num=[1, 2], line_num=[1, 1],
                conf=[90, 50], left=[5, 10], top=[2, 24], width=[30, 25], height=[12, 12])
    with patch.object(pytesseract, "image_to_data", return_value=data) as recognize:
        client = TestClient(app)
        image = np.full((100, 100, 3), 255, dtype=np.uint8)
        _, png = cv2.imencode(".png", image)
        result = client.post("/api/ocr", files={"file": ("page.png", png.tobytes())})
        assert result.status_code == 200
        payload = result.json()
        assert payload["is_draft"] and payload["engine_used"] == "tesseract"
        assert payload["raw_text"] == "മരം\n\nപൂവ്"
        assert payload["lines"][0]["bbox"] == [5, 2, 35, 14]
        assert payload["lines"][0]["confidence"] == .9
        assert payload["lines"][1]["low_confidence"] and payload["warnings"]
        assert recognize.call_args.kwargs["lang"] == "mal"
        input_path = tmp_path / "input.png"
        input_path.write_bytes(png.tobytes())
        output = tmp_path / "result.json"
        plain = tmp_path / "result.txt"
        monkeypatch.setattr(sys, "argv", ["ocr", str(input_path), "--engine", "tesseract", "--output", str(output), "--text-output", str(plain)])
        assert main() == 0
        assert json.loads(output.read_text("utf8")) == payload
        assert plain.read_text("utf8").strip() == payload["raw_text"]


def test_configuration_and_invalid_upload(monkeypatch, tmp_path):
    import sys
    from fastapi.testclient import TestClient
    from server import app
    from ocr.engines.tesseract import TesseractEngine

    monkeypatch.setenv("TESSERACT_CMD", str(tmp_path / "missing"))
    client = TestClient(app)
    assert not client.get("/api/health").json()["native_tesseract_available"]
    with pytest.raises(OCRConfigurationError, match="executable"):
        TesseractEngine()
    monkeypatch.setenv("TESSERACT_CMD", sys.executable)
    monkeypatch.setenv("TESSDATA_DIR", str(tmp_path))
    assert not client.get("/api/health").json()["malayalam_traineddata_available"]
    with pytest.raises(OCRConfigurationError, match="traineddata"):
        TesseractEngine()
    for invalid in (b"", b"not a raster"):
        assert client.post("/api/ocr", files={"file": ("page.png", invalid)}).status_code == 400

def test_native_backend_with_bundled_model():
    from pathlib import Path
    from ocr.engines.tesseract import model_directory, native_available

    if not native_available() or not (model_directory() / "mal.traineddata").is_file():
        pytest.skip("Requires native Tesseract and Malayalam traineddata")
    page = Path(__file__).resolve().parents[1] / "test.png"
    result = process_image(page)
    assert result.is_draft and result.engine_used == "tesseract"
    assert any("\u0d00" <= char <= "\u0d7f" for char in result.raw_text)
    assert all(line.bbox and line.confidence is not None for line in result.lines)


def test_exif_orientation_is_applied_before_recognition(tmp_path):
    from PIL import Image
    page = tmp_path / "rotated.jpg"
    orientation = Image.Exif()
    orientation[274] = 6
    Image.new("RGB", (80, 40)).save(page, exif=orientation)
    assert load_image(page).shape == (80, 40, 3)


def test_oversized_upload():
    from fastapi.testclient import TestClient
    from server import app
    assert TestClient(app).post("/api/ocr", files={"file": ("large.png", b"x" * (20 * 1024**2 + 1))}).status_code == 413
