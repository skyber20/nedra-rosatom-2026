"""Локальный OCR. Все прямоугольники возвращаются в пикселях исходного листа."""

import json
from hashlib import blake2b
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass(frozen=True)
class Word:
    text: str
    box: tuple
    confidence: float
    line_key: tuple = ()

    @property
    def cx(self):
        return (self.box[0] + self.box[2]) / 2

    @property
    def height(self):
        return self.box[3] - self.box[1]


class LocalOCR:
    def __init__(self, directory):
        self.seconds = 0.0
        self.calls = 0
        self.cache_hits = 0
        self.cache = {}
        self.directory = Path(directory)
        self.file = self.directory / "ocr.png"

    def read_many(self, source, boxes, **options):
        """Independent OCR tiles. Reassemble in spatial order before deduplicating labels."""
        from concurrent.futures import ThreadPoolExecutor
        from contextlib import ExitStack
        from os import cpu_count
        from tempfile import TemporaryDirectory
        from time import perf_counter

        boxes = list(boxes)
        workers = min(3, cpu_count() or 1, len(boxes))
        area = sum((x1-x0)*(y1-y0) for x0,y0,x1,y1 in boxes)
        if workers < 2 or len(boxes) < 5 or area < 2_500_000:
            return [self.read(source, box, **options) for box in boxes]
        source.load()
        previous, started = self.seconds, perf_counter()
        results = [None] * len(boxes)
        with ExitStack() as stack:
            readers = [self]
            for _ in range(workers-1):
                folder = stack.enter_context(TemporaryDirectory(dir=self.directory))
                readers.append(stack.enter_context(LocalOCR(folder)))
            def batch(index):
                for pos in range(index, len(boxes), workers):
                    results[pos] = readers[index].read(source, boxes[pos], **options)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(batch, range(workers)))
            self.calls += sum(worker.calls for worker in readers[1:])
            self.cache_hits += sum(worker.cache_hits for worker in readers[1:])
        self.seconds = previous + perf_counter()-started
        return results

    def __enter__(self):
        node = shutil.which("node")
        worker = Path(__file__).with_name("ocr_worker.cjs")
        if not node or not (worker.parent / "node_modules" / "tesseract.js").is_dir():
            raise RuntimeError("Для OCR установите Node.js и выполните npm ci --prefix well_processor.")
        self.process = subprocess.Popen(
            [node, str(worker), str(self.directory)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8",
        )
        return self

    def __exit__(self, *_):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()

    def read(self, source, box, *, lang="rus+eng", psm=11, max_side=1900, zoom=1, exclude=(), whitelist=""):
        from time import perf_counter
        started = perf_counter()
        x0, y0, x1, y1 = box
        cut = source.crop(box).convert("L")
        for a, b, c, d in exclude:
            intersection = (max(a, x0), max(b, y0), min(c, x1), min(d, y1))
            a, b, c, d = intersection
            if a < c and b < d:
                cut.paste(255, (a-x0, b-y0, c-x0, d-y0))
        scale = min(zoom, max_side / max(cut.size))
        if scale != 1:
            cut = cut.resize((max(1, round(cut.width * scale)), max(1, round(cut.height * scale))),
                             Image.Resampling.LANCZOS)
        cut.info.clear()
        key = (cut.size, lang, psm, whitelist, blake2b(cut.tobytes(), digest_size=16).digest())
        reply = self.cache.get(key)
        if reply is None:
            cut.save(self.file, compress_level=1)
            job = {"file": str(self.file), "lang": lang, "psm": psm, "whitelist": whitelist}
            self.process.stdin.write(json.dumps(job) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("Процесс OCR завершился до выдачи результата.")
            reply = json.loads(line)
            if len(self.cache) >= 128:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = reply
            self.calls += 1
        else:
            self.cache_hits += 1
        sx, sy = (x1 - x0) / cut.width, (y1 - y0) / cut.height
        words = []
        for row in reply["tsv"].splitlines():
            fields = row.split("\t", 11)
            if len(fields) != 12 or fields[0] != "5" or not fields[-1].strip():
                continue
            x, y, w, h = map(int, fields[6:10])
            bounds = (x0 + round(x*sx), y0 + round(y*sy),
                      x0 + round((x+w)*sx), y0 + round((y+h)*sy))
            words.append(Word(fields[-1].strip(), bounds, float(fields[10]), tuple(fields[1:5])))
        self.seconds += perf_counter() - started
        return reply["text"].strip(), words


_WELL_ID = re.compile(r"(?:скв[.№-]*)?(?P<id>(?:[а-яёa-z]{1,4}[-‐‑–])?\d{1,6}(?:-?[a-zа-яё]{1,5})?)\.?", re.I)
_ELEVATION = re.compile(r"[-−+]?\d{1,4}[.,]\d{1,3}")


def is_elevation(word):
    return _ELEVATION.fullmatch(word.text.strip("()[]|")) is not None


def printed_collar_elevation(head):
    if head.label and is_elevation(head.label[2]):
        return float(head.label[2].text.strip("()[]|").replace(",", ".").replace("−", "-"))
    return None


def well_identifier(word):
    match = _WELL_ID.fullmatch(word.text.strip("()[]|°"))
    return match["id"] if match else None


def well_labels(words):
    """Пара над одной осью: идентификатор и следующая под ним отметка устья."""
    by_elevation = {}
    for top in words:
        identifier = well_identifier(top)
        if not identifier:
            continue
        choices = []
        for lower in words:
            if not is_elevation(lower):
                continue
            h = max(top.height, lower.height, 1)
            if min(top.height, lower.height) < .54*h:
                continue
            dy = lower.box[1] - top.box[3]
            dx = abs(top.cx - lower.cx)
            if -0.25*h <= dy <= 2.3*h and dx <= 1.9*h:
                choices.append((dx/h + abs(dy/h - .35), lower))
        if choices:
            score, lower = min(choices, key=lambda item: item[0])
            # A nearby title may also end in a number above this elevation.
            # Only the best aligned pair can describe the same printed collar.
            if lower not in by_elevation or score < by_elevation[lower][0]:
                by_elevation[lower] = (score, (identifier, top, lower))
    return [label for _, label in by_elevation.values()]


_RATIO = re.compile(r"(?<!\d)1\s*[:∶]\s*([1-9]\d{0,6}(?:[ .\u00a0]\d{3})?)(?!\d)")
_HORIZONTAL = re.compile(r"гор(?:изонт)?|гориз|по\s*гор|гор\.|rop[.,]|m\s*[гг]\b", re.I)
_VERTICAL = re.compile(r"верт|ве[рp][тt]|be[pр][тt]|по\s*вер|m\s*в\b", re.I)
_LINE_ID = r"(?:\d{1,5}\s*[-–—]\s*\d{1,5}['′’]?|\d{1,5}[а-яa-z]?|[A-ZА-ЯІIVX]{1,5}\s*[-–—]\s*[A-ZА-ЯІIVX]{1,5}['′’]?)"
_LINE = re.compile(r"лини(?:я|и|ю|ей|ям)\s*[-:№]?\s*(" + _LINE_ID + r")(?!\w)", re.I)


def line_ids(text):
    found = []
    for row in text.splitlines():
        for match in _LINE.finditer(row):
            found.append(match[1])
            for tail in re.finditer(r"^\s*(?:,|и\b)\s*(" + _LINE_ID + r")", row[match.end():], re.I):
                found.append(tail[1])
            if "линиям" in row.lower():
                found.extend(re.findall(r"\b\d{1,5}\b", row[match.end():]))
    return list(dict.fromkeys(found))


def legend_sheet_title(text, *, framed):
    """Проверяет название листа в штампе, включая его назначение и реквизиты."""
    title = re.search(r"(?im)^[ \t]*(условные[ \t]+обозначения|легенда)\b(?=[ \t]*(?:$|к\b|для\b))", text)
    if not title:
        return False
    if not framed and not re.search(r"\b(?:приложение\s*\d+|составил[аи]?\s*:|чертил[аи]?\s*:)", text, re.I):
        return False
    if line_ids(text) or re.search(r"\bгеологическ(?:ий\s+разрез|ие\s+разрезы)\b", text, re.I):
        return False
    scope = text[title.end():title.end()+180]
    return bool(re.search(r"\b(?:к|для)\s+(?:[а-яё-]+\s+){0,3}разрез(?:у|ам|а|ов)\b", scope, re.I))


def printed_well_id(original, stamp):
    """Уточняет только сходные суффиксы по явно напечатанному списку скважин."""
    match = re.search(r"по\s+скважинам\s*[:№]?\s*((?:\d{1,6}[a-zа-я]?\s*[,;]\s*)+"
                      r"\d{1,6}[a-zа-я]?)", stamp, re.I)
    if not match:
        return original
    ids = re.findall(r"\d{1,6}[a-zа-я]?", match[1], re.I)
    if original in ids:
        return original
    similar = ({"г", "r", "1", "i"}, {"а", "a"}, {"б", "b"}, {"в", "b"})
    choices = [v for v in ids if v[:-1] == original[:-1] and
               any({v[-1].lower(), original[-1].lower()} <= group for group in similar)]
    return choices[0] if len(choices) == 1 else original


def scale_axis(text):
    horizontal = _HORIZONTAL.search(text)
    vertical = _VERTICAL.search(text)
    if horizontal and not vertical:
        return "horizontal"
    if vertical and not horizontal:
        return "vertical"
    return None


def read_scales(text):
    """Неопознанная ось остаётся пустой. Общий масштаб требует явной подписи."""
    rows = [row.strip() for row in text.splitlines() if row.strip()]
    axes = {"horizontal": set(), "vertical": set()}
    common = set()
    for index, row in enumerate(rows):
        matches = list(_RATIO.finditer(row))
        start = 0
        for match in matches:
            value = int(re.sub(r"\D", "", match[1]))
            prefix = row[start:match.start()]
            if not prefix.strip() and index and len(matches) == 1:
                prefix = rows[index-1] if not _RATIO.search(rows[index-1]) else ""
            axis = scale_axis(prefix)
            if axis:
                axes[axis].add(value)
            elif "асштаб" in prefix.lower() or re.search(r"(?:^|\s)[мm]\s*\.?\s*$", prefix, re.I):
                common.add(value)
            start = match.end()
    if not any(axes.values()) and len(common) == 1:
        return dict.fromkeys(axes, next(iter(common)))
    return {axis: next(iter(values)) if len(values) == 1 else None for axis, values in axes.items()}
