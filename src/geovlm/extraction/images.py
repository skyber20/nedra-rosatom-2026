import base64
import hashlib
import io
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps
from pypdf import PdfReader

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}


@dataclass(frozen=True)
class Source:
    path: Path
    page: int | None = None
    image: int | None = None

    @property
    def key(self) -> str:
        if self.page is None:
            return self.path.name
        return f"{self.path.name}__p{self.page:04d}_i{self.image or 0:02d}"

    def metadata(self) -> dict:
        return {"path": str(self.path), "page": self.page, "image": self.image}


@dataclass(frozen=True)
class Raster:
    data: bytes
    mime: str
    width: int
    height: int

    def data_url(self) -> str:
        return f"data:{self.mime};base64," + base64.b64encode(self.data).decode("ascii")

    def metadata(self) -> dict:
        return {"width": self.width, "height": self.height, "mime": self.mime,
                "sha256": hashlib.sha256(self.data).hexdigest()}


def raster_from_bytes(data: bytes) -> Raster:
    """Return one upright raster, compositing transparent pixels on white paper."""
    with Image.open(io.BytesIO(data)) as original:
        if getattr(original, "n_frames", 1) != 1:
            raise ValueError("Ожидается один кадр в растровом файле")
        # Preserve native resolution and the original encoding whenever display is unambiguous.
        if (original.format in {"JPEG", "PNG", "WEBP"} and original.mode in {"RGB", "L"}
                and original.getexif().get(274, 1) == 1 and "transparency" not in original.info):
            return Raster(data, Image.MIME[original.format], *original.size)
        frame = ImageOps.exif_transpose(original).convert("RGBA")
        rgb = Image.new("RGB", frame.size, "white")
        rgb.paste(frame, mask=frame.getchannel("A"))
        with io.BytesIO() as buffer:
            rgb.save(buffer, format="PNG")
            return Raster(buffer.getvalue(), "image/png", *rgb.size)


def selected_pages(spec: str | None, count: int) -> list[int]:
    if spec is None:
        return list(range(1, count + 1))
    selected = set()
    for token in spec.split(","):
        first, separator, last = token.strip().partition("-")
        start = int(first)
        end = int(last) if separator else start
        if not 1 <= start <= end <= count:
            raise ValueError(f"Недопустимый диапазон {token!r} для PDF из {count} страниц")
        selected.update(range(start, end + 1))
    return sorted(selected)


class ImageSources:
    """Keep PDFs open while reading native embedded rasters on the caller's thread."""

    def __init__(self, stack: ExitStack):
        self.stack = stack
        self.documents: dict[Path, PdfReader] = {}

    def pdf(self, path: Path) -> PdfReader:
        if path not in self.documents:
            self.documents[path] = PdfReader(self.stack.enter_context(path.open("rb")))
        return self.documents[path]

    def legend(self, path: Path, page: int | None, image: int | None) -> Source:
        path = path.resolve(strict=True)
        if path.suffix.lower() != ".pdf":
            if page is not None or image is not None:
                raise ValueError("--legend-page и --legend-image применимы только к PDF")
            return Source(path)
        pages = self.pdf(path).pages
        if page is None and len(pages) != 1:
            raise ValueError("Укажите --legend-page для многостраничной легенды")
        page = 1 if page is None else page
        if not 1 <= page <= len(pages):
            raise ValueError("Страница легенды вне диапазона")
        count = len(pages[page - 1].images)
        if image is None and count != 1:
            raise ValueError(f"На странице легенды {count} растров. Выберите --legend-image начиная с 1")
        image = 1 if image is None else image
        if not 1 <= image <= count:
            raise ValueError("Номер растра легенды вне диапазона")
        return Source(path, page, image)

    def cases(self, path: Path, pages: str | None) -> list[Source]:
        path = path.resolve(strict=True)
        if pages is not None and (path.is_dir() or path.suffix.lower() != ".pdf"):
            raise ValueError("--pages применяется к одному PDF")
        if path.is_dir():
            paths = sorted(p for p in path.iterdir() if p.is_file()
                           and p.suffix.lower() in IMAGE_SUFFIXES | {".pdf"})
        else:
            paths = [path]
        result = []
        for item in paths:
            if item.suffix.lower() in IMAGE_SUFFIXES:
                result.append(Source(item))
            elif item.suffix.lower() == ".pdf":
                doc = self.pdf(item)
                for page in selected_pages(pages, len(doc.pages)):
                    count = len(doc.pages[page - 1].images)
                    if not count:
                        result.append(Source(item, page))
                    result.extend(Source(item, page, index) for index in range(1, count + 1))
            else:
                raise ValueError(f"Неподдерживаемый тип входа: {item.name}")
        return result

    def read(self, source: Source) -> Raster:
        if source.page is None:
            return raster_from_bytes(source.path.read_bytes())
        if source.image is None:
            raise ValueError("На странице нет встроенного растра. Передайте растровый экспорт страницы")
        page = self.pdf(source.path).pages[source.page - 1]
        key = page.images.keys()[source.image - 1]
        if isinstance(key, str) and "/Resources" in page:
            collection = page["/Resources"].get("/XObject")
            objects = collection.get_object() if collection is not None else {}
            if key in objects:
                obj = objects[key]
                space = obj.get("/ColorSpace")
                if space is not None:
                    space = space.get_object()
                direct_color = space in ("/DeviceRGB", "/DeviceGray") or (
                    isinstance(space, list) and len(space) == 2 and space[0] == "/ICCBased"
                    and space[1].get_object().get("/N") in (1, 3)
                )
                if (obj.get("/Filter") == "/DCTDecode" and direct_color and
                        not any(k in obj for k in ("/Decode", "/SMask", "/Mask"))):
                    return raster_from_bytes(obj.get_data())
        return raster_from_bytes(page.images[key].data)
