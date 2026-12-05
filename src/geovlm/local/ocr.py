"""Offline OCR and translation of word boxes back to source-image pixels."""
import io
import re
from dataclasses import dataclass
from math import isfinite
from typing import Callable

from PIL import Image, ImageOps


@dataclass(frozen=True)
class Word:
    text: str
    box: tuple[float, float, float, float]

    @property
    def center(self):
        x, y, right, bottom = self.box
        return (x + right)/2, (y + bottom)/2

    @property
    def value(self):
        token = self.text.replace(",", ".").replace("−", "-")
        if not re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", token):
            return None
        value = float(token)
        return value if isfinite(value) else None


Reader = Callable[[Image.Image], list[Word]]


def vision_words(image: Image.Image) -> list[Word]:
    """Run offline Apple Vision OCR; return boxes in pixels of the supplied crop."""
    try:
        import objc
        import Vision
        from Foundation import NSData
    except ImportError as exc:
        raise RuntimeError("Для OCR пилота нужен macOS и пакет проекта [local].") from exc
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    raw = buffer.getvalue()
    with objc.autorelease_pool():
        data = NSData.dataWithBytes_length_(raw, len(raw))
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, {})
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        request.setRecognitionLanguages_(["en-US"])
        request.setUsesLanguageCorrection_(False)
        ok, error = handler.performRequests_error_([request], None)
        if not ok:
            raise RuntimeError(f"Системный OCR macOS не смог обработать кроп ({error or 'Vision недоступен'}).")
        words = []
        for observation in request.results():
            candidates = observation.topCandidates_(1)
            if not candidates:
                continue
            text = candidates[0]
            line = str(text.string())
            tokens = list(re.finditer(r"\S+", line))
            for token in tokens:
                location = observation
                if len(tokens) > 1:
                    # Vision takes NSRange in UTF-16 code units.
                    start = len(line[:token.start()].encode("utf-16-le")) // 2
                    length = len(token.group().encode("utf-16-le")) // 2
                    location, _ = text.boundingBoxForRange_error_((start, length), None)
                    if location is None:
                        continue
                origin, size = location.boundingBox()
                x, y = origin
                w, h = size
                words.append(Word(token.group(), (x*image.width, (1-y-h)*image.height,
                                                  (x+w)*image.width, (1-y)*image.height)))
        return words


def read_crop(crop, origin, reader: Reader, padding=0):
    if not crop.width or not crop.height:
        return []
    a, b = origin
    if padding:
        crop = ImageOps.expand(crop, border=padding, fill="white")
        a -= padding
        b -= padding
    crop = crop.resize((2*crop.width, 2*crop.height), Image.Resampling.LANCZOS)
    words = []
    for word in reader(crop):
        x1, y1, x2, y2 = word.box
        words.append(Word(word.text, (a+x1/2, b+y1/2, a+x2/2, b+y2/2)))
    return words
