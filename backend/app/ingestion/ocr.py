"""OCR fallback for scanned pages, using Tesseract via pytesseract."""
import io
import logging
import shutil
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import fitz
import pytesseract
from PIL import Image

from app.config import get_settings

logger = logging.getLogger(__name__)

# Default install location of the UB-Mannheim Windows build.
_WINDOWS_DEFAULT = Path("C:/Program Files/Tesseract-OCR/tesseract.exe")


@dataclass(frozen=True)
class OcrResult:
    text: str
    mean_confidence: float | None  # 0-100, averaged over recognised words


@lru_cache
def is_tesseract_available() -> bool:
    """Configure pytesseract with the Tesseract binary and report whether it works."""
    settings = get_settings()
    cmd = settings.tesseract_cmd or shutil.which("tesseract")
    if not cmd and _WINDOWS_DEFAULT.exists():
        cmd = str(_WINDOWS_DEFAULT)
    if not cmd:
        logger.warning("Tesseract not found; scanned pages will be marked ocr_unavailable.")
        return False
    pytesseract.pytesseract.tesseract_cmd = cmd
    try:
        pytesseract.get_tesseract_version()
        return True
    except (pytesseract.TesseractNotFoundError, OSError):
        logger.warning("Tesseract at %s could not be run.", cmd)
        return False


def render_page(page: fitz.Page, dpi: int) -> Image.Image:
    """Render a page to a grayscale image. 300 DPI is the usual sweet spot for Tesseract accuracy."""
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
    return Image.open(io.BytesIO(pix.tobytes("png")))


def ocr_page(page: fitz.Page, dpi: int, language: str) -> OcrResult:
    """OCR one page, rebuilding line structure from Tesseract's word-level output."""
    image = render_page(page, dpi)
    data = pytesseract.image_to_data(image, lang=language, output_type=pytesseract.Output.DICT)

    lines: dict[tuple[int, int, int], list[str]] = {}
    confidences: list[float] = []
    for i, word in enumerate(data["text"]):
        word = word.strip()
        conf = float(data["conf"][i])
        if not word or conf < 0:  # conf == -1 marks non-word boxes (blocks, lines)
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
        confidences.append(conf)

    text = "\n".join(" ".join(words) for _, words in sorted(lines.items()))
    mean_conf = round(sum(confidences) / len(confidences), 2) if confidences else None
    return OcrResult(text=text, mean_confidence=mean_conf)
