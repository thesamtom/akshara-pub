from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from threading import Lock

from .base import OCREngine, OCRLine, OCRParagraph, OCRResult
from ..errors import OCRConfigurationError, OCRProcessingError, NoTextDetectedError


# PyTesseract uses process-global executable and subprocess environment settings.
_engine_lock = Lock()


def executable(command=None):
    selected = command or os.environ.get("TESSERACT_CMD")
    if selected:
        return shutil.which(selected)
    detected = shutil.which("tesseract")
    if not detected and os.name == "nt":
        standard = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Tesseract-OCR/tesseract.exe"
        detected = shutil.which(str(standard))
    return detected


def native_available():
    command = executable()
    if not command:
        return False
    try:
        result = subprocess.run([command, "--version"], capture_output=True, timeout=3, check=False)
        return result.returncode == 0 and b"tesseract" in (result.stdout + result.stderr).lower()
    except (OSError, subprocess.TimeoutExpired):
        return False


def model_directory(directory=None):
    return Path(directory or os.environ.get("TESSDATA_DIR") or Path(__file__).resolve().parents[1] / "tessdata").resolve()


class TesseractEngine(OCREngine):
    """Local Malayalam recognizer. Requires Tesseract plus Malayalam `mal.traineddata`."""

    name = "tesseract"

    def __init__(
        self,
        tesseract_cmd: str | None = None,
        psm: int = 6,
        tessdata_dir: str | None = None,
    ):
        try:
            import pytesseract
        except ImportError as error:
            raise OCRConfigurationError("Tesseract backend requires `pytesseract`; install requirements.txt.") from error
        self.pytesseract = pytesseract
        self.command = executable(tesseract_cmd)
        if not self.command:
            raise OCRConfigurationError("Tesseract executable unavailable. Install Tesseract or set TESSERACT_CMD.")
        self.tessdata_dir = model_directory(tessdata_dir)
        if not (self.tessdata_dir / "mal.traineddata").is_file():
            raise OCRConfigurationError("Malayalam mal.traineddata unavailable. Check TESSDATA_DIR.")
        self.language, self.psm = "mal", psm

    def extract(self, image) -> OCRResult:
        try:
            with _engine_lock:
                previous_cmd = self.pytesseract.pytesseract.tesseract_cmd
                previous_dir = os.environ.get("TESSDATA_PREFIX")
                try:
                    self.pytesseract.pytesseract.tesseract_cmd = self.command
                    os.environ["TESSDATA_PREFIX"] = str(self.tessdata_dir)
                    data = self.pytesseract.image_to_data(
                        image, lang=self.language, config=f"--psm {self.psm}", output_type=self.pytesseract.Output.DICT,
                        timeout=60,
                    )
                finally:
                    self.pytesseract.pytesseract.tesseract_cmd = previous_cmd
                    if previous_dir is None:
                        os.environ.pop("TESSDATA_PREFIX", None)
                    else:
                        os.environ["TESSDATA_PREFIX"] = previous_dir
        except self.pytesseract.TesseractNotFoundError as error:
            raise OCRConfigurationError("Tesseract executable unavailable.") from error
        except self.pytesseract.TesseractError as error:
            raise OCRConfigurationError(
                f"Tesseract failed. Confirm Malayalam traineddata (`{self.language}`) is installed: {error}"
            ) from error
        except (OSError, RuntimeError) as error:
            raise OCRProcessingError(f"Tesseract could not run: {error}") from error

        lines: list[OCRLine] = []
        groups: dict[tuple[int, int, int], list[int]] = {}
        for index, text in enumerate(data["text"]):
            key = (data["block_num"][index], data["par_num"][index], data["line_num"][index])
            if text.strip():
                groups.setdefault(key, []).append(index)
        paragraphs = {}
        for (block, paragraph, _), indices in groups.items():
            words = [data["text"][index].strip() for index in indices]
            confidences = [float(data["conf"][index]) for index in indices if float(data["conf"][index]) >= 0]
            x1 = min(data["left"][index] for index in indices)
            y1 = min(data["top"][index] for index in indices)
            x2 = max(data["left"][index] + data["width"][index] for index in indices)
            y2 = max(data["top"][index] + data["height"][index] for index in indices)
            lines.append(OCRLine(" ".join(words), sum(confidences) / (100 * len(confidences)) if confidences else None, (x1, y1, x2, y2)))
            paragraphs.setdefault((block, paragraph), []).append(lines[-1])
        if not lines:
            raise NoTextDetectedError("Tesseract detected no text in this image.")
        return OCRResult(raw_text="\n".join(line.text for line in lines), lines=lines, paragraphs=[
            OCRParagraph("\n".join(line.text for line in group), group) for group in paragraphs.values()
        ], engine_used=self.name)
