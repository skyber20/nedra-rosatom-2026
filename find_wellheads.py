"""Поиск устьев сверху вниз: поверхность грунта -> треугольник -> ствол.

Работает с исходными растрами PDF и отдельными изображениями. Координаты
отсчитываются вправо и вниз от верхнего левого угла каждого исходного растра,
а не страницы PDF. (x_px, y_px) — пересечение ствола с поверхностью грунта.
Несколько разрезов на одном листе обрабатываются независимо.

Пример:
    python find_wellheads.py source.pdf --pages 1 2 46 --output heads.json
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader


@dataclass(frozen=True)
class TriangleMatch:
    x_px: int
    base_y_px: int
    similarity: float
    bbox_px: tuple[int, int, int, int]


@dataclass(frozen=True)
class Wellhead:
    x_px: int
    y_px: int
    similarity: float
    surface_id: int
    triangle_bbox_px: tuple[int, int, int, int]
    triangle_orientation: str = "up"


@dataclass
class GroundLine:
    points: list[tuple[int, int]]
    clear_above_fraction: float

    def y_at(self, x):
        return np.interp(x, [p[0] for p in self.points], [p[1] for p in self.points])


def _runs(values):
    """Полуоткрытые интервалы True в одномерном массиве."""
    changes = np.diff(np.r_[False, values, False].view(np.int8))
    return zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))


def triangle_templates():
    # Верхушка и боковые стороны. Основание часто сливается с грунтом.
    scale = 8
    base = Image.new("L", (17 * scale, 19 * scale), 255)
    outline = [(8.1, 0.9), (14.8, 18.9), (12, 18.9), (8.2, 7.1),
               (4.4, 18.9), (1.8, 18.9)]
    ImageDraw.Draw(base).polygon([(x * scale, y * scale) for x, y in outline], fill=10)
    base = base.resize((17, 19), Image.Resampling.LANCZOS)
    templates = []
    for factor in (0.64, 0.8, 1.0, 1.24, 1.55, 1.92, 2.2):
        size = (round(base.width * factor), round(base.height * factor))
        kernel = np.array(base.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
        kernel -= kernel.mean()
        unit = kernel / np.linalg.norm(kernel)
        templates.extend((unit, np.ascontiguousarray(unit[::-1])))
    return templates


def find_ground_lines(gray):
    """Ищет протяжённые контуры с преимущественно пустой полосой сверху.

    Геометрия ищется на уменьшенной бинарной копии с сохранением тонких штрихов
    (max pooling). В каждой вертикальной полосе сканируем сверху вниз.
    Короткие подчёркивания не проходят проверку протяжённости. Линии плана
    и рамки окончательно отсекаются проверкой треугольника и ствола.
    """
    scale = max(1, int(np.ceil(max(gray.shape) / 2400)))
    mask = np.pad(gray < 200, ((0, -gray.shape[0] % scale),
                             (0, -gray.shape[1] % scale)))
    height, width = mask.shape
    mask = mask.reshape(height // scale, scale, width // scale, scale).any(axis=(1, 3))
    height, width = mask.shape
    spread = mask.copy()
    spread[1:] |= mask[:-1]
    spread[:-1] |= mask[1:]
    step = 12
    columns = width // step
    if not columns:
        return []
    scores = spread[:, :columns * step].reshape(height, columns, step).mean(axis=2)
    paths, active = [], []
    for column in range(columns):
        # Верхняя кромка, а не середина: плотная штриховка тонкого верхнего
        # пласта может сливаться с поверхностью на уменьшенной копии.
        nodes = [int(start) + 1 for start, _ in _runs(scores[:, column] >= 0.75)]
        active = [path for path in active if column - path[-1][0] <= 3]
        pairs = sorted(
            (abs(y - path[-1][1]), node_index, path_index)
            for node_index, y in enumerate(nodes)
            for path_index, path in enumerate(active)
            if abs(y - path[-1][1]) <= 4 * (column - path[-1][0])
        )
        used_nodes, used_paths = set(), set()
        for _, node_index, path_index in pairs:
            if node_index in used_nodes or path_index in used_paths:
                continue
            active[path_index].append((column, nodes[node_index]))
            used_nodes.add(node_index)
            used_paths.add(path_index)
        for node_index, y in enumerate(nodes):
            if node_index not in used_nodes:
                path = [(column, y)]
                paths.append(path)
                active.append(path)

    result = []
    min_width = max(100, min(gray.shape[1] * 0.08, 320))
    for path in paths:
        span = path[-1][0] - path[0][0] + 1
        if span * step * scale < min_width or len(path) / span < 0.65:
            continue
        clear = []
        for column, y in path:
            if y < 5 or y > height - 4:
                continue
            x = column * step
            # Подписи и стрелки могут занимать ближайшую полосу над грунтом.
            # Проверяем также более высокие полосы; сам контур по-прежнему
            # должен быть протяжённым, а устье — иметь треугольник и ствол.
            bands = [mask[max(0, y - a):max(0, y - b), x:x + step]
                     for a, b in ((12, 3), (24, 12), (40, 24))
                     if max(0, y - b) > max(0, y - a)]
            clear.append(any(float(band.mean()) < 0.12 for band in bands))
        if not clear or np.mean(clear) < 0.7:
            continue
        points = [(int((x + 0.5) * step * scale), int(y * scale)) for x, y in path]
        result.append(GroundLine(points, float(np.mean(clear))))
    return sorted(result, key=lambda line: float(np.median([p[1] for p in line.points])))


def best_match(gray, x, y, templates, score_threshold=0.75):
    """Проверяет треугольник только в окрестности предполагаемого устья."""
    best = None
    for kernel in templates:
        height, width = kernel.shape
        left = max(0, x - width // 2 - 4)
        top = max(0, y - height - 17)
        region = gray[top:y + 12, left:x + width // 2 + 5]
        if region.shape[0] < height or region.shape[1] < width:
            continue
        try:
            import cv2
        except ImportError:
            patches = sliding_window_view(region, kernel.shape).astype(np.float32)
            patches -= patches.mean(axis=(-2, -1), keepdims=True)
            norm = np.sqrt(np.einsum("ijmn,ijmn->ij", patches, patches))
            scores = np.einsum("mn,ijmn->ij", kernel, patches) / np.maximum(1., norm)
        else:
            scores = cv2.matchTemplate(region.astype(np.float32), kernel, cv2.TM_CCOEFF_NORMED)
        row, col = np.unravel_index(scores.argmax(), scores.shape)
        score = float(scores[row, col])
        if score >= score_threshold and (best is None or score > best.similarity):
            x0, y0 = left + int(col), top + int(row)
            best = TriangleMatch(x0 + width // 2, y0 + height + 1, score,
                                 (x0, y0, x0 + width, y0 + height))
    return best


def _vertical_candidates(gray, line, min_length, tolerance):
    """Ищет стволы в узкой полосе под контуром, не во всём изображении."""
    xs = np.arange(line.points[0][0], line.points[-1][0] + 1)
    ground_ys = np.rint(line.y_at(xs)).astype(int)
    rows = ground_ys[None, :] + np.arange(-tolerance, tolerance + min_length + 1)[:, None]
    inside = (rows >= 0) & (rows < gray.shape[0])
    ink = (gray[np.clip(rows, 0, gray.shape[0] - 1), xs[None, :]] < 190) & inside
    sums = np.pad(ink.cumsum(axis=0, dtype=np.int32), ((1, 0), (0, 0)))
    possible = sums[min_length:] - sums[:-min_length] >= min_length * 0.90
    for index in np.flatnonzero(possible.any(axis=0)):
        ground_y = int(ground_ys[index])
        yield int(xs[index]), ground_y - tolerance + int(possible[:, index].argmax())


def _ground_y(gray, x, estimate, tolerance):
    """Уточняет высоту поверхности по штриху слева и справа от знака."""
    top, bottom = max(0, estimate - tolerance), min(gray.shape[0], estimate + tolerance + 1)
    heights = []
    for start, stop in ((x - 60, x - 24), (x + 24, x + 60)):
        region = gray[top:bottom, max(0, start):max(0, min(gray.shape[1], stop))]
        if region.size == 0:
            continue
        scores = (region < 200).mean(axis=1)
        if scores.max() < 0.35:
            continue
        # Первый достаточно непрерывный штрих сверху: более толстая граница
        # нижнего пласта не должна перетянуть точку устья вниз.
        rows = scores >= max(0.35, float(scores.max()) * 0.65)
        start_row, stop_row = next(_runs(rows))
        heights.append(top + (int(start_row) + int(stop_row) - 1) / 2)
    return int(round(float(np.mean(heights)))) if heights else estimate


def _shaft_trace_end(gray, x, y, max_gap=8):
    """Конец видимого фрагмента ствола; не оценка положения забоя."""
    ink = (gray[y:, max(0, x - 2):min(gray.shape[1], x + 3)] < 190).any(axis=1)
    for start, stop in _runs(~ink):
        if stop - start >= max_gap:
            return y + int(start)
    return gray.shape[0]


# Sample the cap, white interior and narrowing sides of ▽. The bottom rows
# can be crossed by the terrain, so the terrain is located independently.
_DOWN_X = np.linspace(-.57, .57, 29)
_DOWN_Y = np.linspace(-.08, .90, 31)[:, None]
_EDGE = .5*(1-_DOWN_Y) - abs(_DOWN_X)
_DOWN_INK = ((_DOWN_Y >= 0) & (_EDGE >= 0) & ((_DOWN_Y < .13) | (_EDGE < .13))).astype(np.float32)
_DOWN_INK -= _DOWN_INK.mean()
_DOWN_INK /= np.linalg.norm(_DOWN_INK)


def _thin_downward_outline(gray, x, cap, width):
    """Оценить две тонкие стороны ▽ и проверить, что они сходятся к одной вершине."""
    radius = width // 2 + 3
    if x - radius < 0 or x + radius >= gray.shape[1] or cap + 2 * width >= gray.shape[0]:
        return None
    columns = np.arange(-radius, radius + 1)
    rows = np.arange(max(2, round(.16 * width)), max(6, round(.78 * width)) + 1)
    strip = 255 - gray[cap + rows[:, None], x + columns].astype(np.float32)
    left_peaks = strip[:, :radius].argmax(axis=1)
    right_peaks = strip[:, radius + 1:].argmax(axis=1) + radius + 1
    peaks = np.column_stack((left_peaks, right_peaks))
    if (peaks == 0).any() or (peaks == len(columns) - 1).any():
        return None

    # На скане один штрих делит свою плотность между соседними пикселями.
    samples = peaks[:, :, None] + np.arange(-1, 2)
    weights = np.maximum(0., strip[np.arange(len(rows))[:, None, None], samples] - 12)
    if weights.max(axis=2).min() < 35:
        return None
    edges = (weights * columns[samples]).sum(axis=2) / weights.sum(axis=2)
    # Там, где поверхность или подпись пересекает знак, самый тёмный пиксель
    # строки может принадлежать соседнему штриху. Медиана попарных наклонов
    # сохраняет направление стороны по остальным строкам.
    first, last = np.triu_indices(len(rows), k=1)
    slopes = np.median((edges[last] - edges[first]) / (rows[last] - rows[first])[:, None], axis=0)
    intercepts = np.median(edges - rows[:, None] * slopes, axis=0)
    if slopes[0] <= 0 or slopes[1] >= 0:
        return None
    height = (intercepts[1] - intercepts[0]) / (slopes[0] - slopes[1])
    apex = intercepts[0] + slopes[0] * height
    cap_ends = np.array([-1, 1]) * (width - 1) / 2
    if (not .85 * width <= height <= 1.9 * width or abs(apex) > max(1.5, .12 * width)
            or np.max(abs(intercepts - cap_ends)) > max(2.5, .16 * width)):
        return None

    # Сравнить ожидаемые тонкие штрихи и светлую середину с исходным растром.
    # В нижней части проверяются также строки, не участвовавшие в подгонке сторон.
    rows = np.arange(max(2, round(.12 * height)), round(.85 * height) + 1)
    sides = rows[:, None] * slopes + intercepts
    distance = np.min(abs(columns[None, :, None] - sides[:, None, :]), axis=2)
    sigma = np.clip(.038 * width, .62, 1.25)
    support = (columns >= sides[:, 0, None] - 2.5 * sigma) & (columns <= sides[:, 1, None] + 2.5 * sigma)
    template = np.exp(-.5 * (distance[support] / sigma) ** 2)
    ink = 255 - gray[cap + rows[:, None], x + columns][support].astype(np.float32)
    template -= template.mean()
    ink -= ink.mean()
    score = np.dot(ink, template) / max(1., np.linalg.norm(ink) * np.linalg.norm(template))
    return x + round(float(apex)), cap + round(float(height)), float(score)


def _crossing_y(gray, x, tip, width, *, near_tip=False, allow_bend=False):
    """Fit the surface on both sides of the triangle, including on sloping ground."""
    inner, outer = (.35, .9) if near_tip else (.64, 1.6)
    distances = np.arange(max(3, round(inner * width)), max(6, round(outer * width)) + 1)
    offsets = np.r_[-distances, distances]
    if x+offsets.min() < 0 or x+offsets.max() >= gray.shape[1]:
        return None
    # Поверхность может пересекать нижнюю часть знака чуть выше вершины.
    radius = max(3, round((.55 if allow_bend else .24) * width))
    centers = np.arange(tip-radius, tip+radius+1)
    slopes = np.linspace(-.9, .9, 43)
    rows = np.rint(centers[:, None, None] + slopes[None, :, None]*offsets).astype(int)
    if rows.min() < 1 or rows.max() >= gray.shape[0]-1:
        return None
    mid = gray[rows, x+offsets]
    dark = np.minimum(np.minimum(gray[rows-1, x+offsets], gray[rows+1, x+offsets]), mid) < 190
    if allow_bend:
        # У излома оба склона приходят в одну точку на стволе под разными углами.
        sides = []
        for mask, pixels in zip(np.split(dark, 2, axis=2), np.split(mid, 2, axis=2)):
            coverage = mask.mean(axis=2)
            scores = np.where(coverage >= .78, coverage + (255 - pixels.mean(axis=2)) / 255, -1.)
            sides.append(scores.max(axis=1))
        both = np.minimum(*sides)
        return int(centers[both.argmax()]) if both.max() >= 0 else None
    coverage = np.minimum(*[side.mean(axis=2) for side in np.split(dark, 2, axis=2)])
    score = np.where(coverage >= .78, coverage + (255-mid.mean(axis=2))/255, -1.)
    if score.max() < 0:
        return None
    return int(centers[np.unravel_index(score.argmax(), score.shape)[0]])


def downward_collars(gray, box, score_threshold=.75, surface=None):
    """Find hollow downward signs with a terrain crossing and a solid or dashed shaft."""
    left, top, right, bottom = box
    ink = gray[top:bottom, left:right] < 175
    if not ink.size:
        return []
    edges = np.diff(np.pad(ink, ((0, 0), (1, 1))).view(np.int8), axis=1)
    ys, starts = np.nonzero(edges == 1)
    _, stops = np.nonzero(edges == -1)
    widths = stops-starts
    xs = left+(starts+stops-1)//2
    ys += top
    j = ys + np.maximum(2, np.rint(.35*widths).astype(int))
    keep = (starts > 0) & (stops < ink.shape[1]) & (widths >= 7) & (widths <= 74) & (ys >= 2) & (j < gray.shape[0])
    if surface is not None:
        gap = surface.y_at(xs)-ys
        keep &= (gap > .65*widths-8) & (gap < 2*widths+8)
    out = []
    for x, cap, w, inner_y in zip(xs[keep], ys[keep], widths[keep], j[keep]):
        if gray[cap-2, x] < 175 or gray[inner_y, x] < 190:
            continue
        side = max(2, round(.35*w))
        pad = max(1, round(.1*w))
        if any(gray[inner_y, u-pad:u+pad+1].min() > 175 for u in (x-side, x+side)):
            continue
        heights = np.unique(np.rint(w*np.arange(.85, 1.86, .1)).astype(int))
        sample_y = cap + np.rint(heights[:, None, None]*_DOWN_Y).astype(int)
        sample_x = x + np.rint(w*_DOWN_X).astype(int)
        if sample_y.min() < 0 or sample_y.max() >= gray.shape[0] or sample_x.min() < 0 or sample_x.max() >= gray.shape[1]:
            continue
        patches = 255-gray[sample_y, sample_x].astype(np.float32)
        patches -= patches.mean(axis=(1, 2), keepdims=True)
        scores = np.einsum("ijk,jk->i", patches, _DOWN_INK) / np.maximum(1., np.linalg.norm(patches, axis=(1, 2)))
        best = int(scores.argmax())
        score = float(scores[best])
        tip = int(cap+heights[best])
        thin = score < score_threshold
        cap_x = x
        if thin:
            outline = _thin_downward_outline(gray, x, cap, w)
            if outline is None or outline[2] < score_threshold:
                continue
            x, tip, score = outline
        y = _crossing_y(gray, x, tip, w)
        if thin:
            local_y = _crossing_y(gray, x, tip, w, near_tip=True, allow_bend=y is None)
            if local_y is not None:
                y = local_y
        if y is None or (surface is not None and abs(surface.y_at(x)-y) > max(12, .55*w)):
            continue
        start = y + max(3, round(.18*w))
        length = max(18, round(1.6*w))
        axis = (gray[start:start+length, x-1:x+2] < 185).any(axis=1)
        if len(axis) < length or any(part.mean() < .4 for part in np.array_split(axis, 2)):
            continue
        end = _shaft_trace_end(gray, x, start, max_gap=max(8, round(.6*w)))
        if end < start+length:
            continue
        bounds = (int(cap_x-w//2), int(cap), int(cap_x+(w+1)//2), y+1)
        out.append((TriangleMatch(int(x), y, score, bounds), end))
    return out


def _downward_on_surface(gray, line, score_threshold):
    # Keep native pixels. Bound memory even on wide sheets with steep relief.
    start, stop = line.points[0][0], line.points[-1][0]+1
    for left in range(start, stop, 700):
        right = min(stop, left+700)
        ground = line.y_at(np.arange(left, right))
        box = (max(0, left-40), max(0, int(ground.min())-150),
               min(gray.shape[1], right+40), min(gray.shape[0], int(ground.max())+8))
        for match, end in downward_collars(gray, box, score_threshold, line):
            if left <= match.x_px < right:
                yield match, end


def analyze(image, templates=None, score_threshold=0.75):
    """Подтверждает поверхности и устья, проходя возможные контуры сверху вниз."""
    if not 0 < score_threshold <= 1:
        raise ValueError('Порог сходства должен быть больше 0 и не больше 1')
    templates = triangle_templates() if templates is None else templates
    gray = np.asarray(image.convert('L'))
    min_length = max(35, round(gray.shape[0] * 0.01))
    tolerance = max(16, int(np.ceil(max(gray.shape) / 2400)) * 3)
    selected, surfaces, accepted = [], [], []
    for line in find_ground_lines(gray):
        candidates = []
        for x, y in _vertical_candidates(gray, line, min_length, tolerance):
            match = best_match(gray, x, y, templates, score_threshold)
            if match is None:
                # Вертикальный штрих может начинаться у вершины треугольника,
                # выше устья. Тогда первое окно обрезает основание знака.
                match = best_match(gray, x, int(round(line.y_at(x))),
                                   templates, score_threshold)
            if match is None:
                continue
            surface_y = int(round(line.y_at(match.x_px)))
            if abs(match.base_y_px - surface_y) > tolerance + 3:
                continue
            # Нижняя граница слоя уже найденного разреза не становится
            # новой поверхностью из-за треугольника в штриховке.
            if any(previous.points[0][0] <= match.x_px <= previous.points[-1][0]
                   and previous.y_at(match.x_px) + tolerance < match.base_y_px <= end
                   for previous, end in accepted):
                continue
            start = max(surface_y, match.base_y_px)
            end = _shaft_trace_end(gray, match.x_px, start + min(25, min_length // 3))
            if end - start < min_length:
                continue
            ground_y = _ground_y(gray, match.x_px, surface_y, tolerance)
            head = Wellhead(match.x_px, ground_y, match.similarity, len(surfaces) + 1,
                            match.bbox_px)
            candidates.append((head, end))

        for match, end in _downward_on_surface(gray, line, score_threshold):
            if any(previous.points[0][0] <= match.x_px <= previous.points[-1][0]
                   and previous.y_at(match.x_px) + tolerance < match.base_y_px <= depth
                   for previous, depth in accepted):
                continue
            head = Wellhead(match.x_px, match.base_y_px, match.similarity, len(surfaces)+1,
                            match.bbox_px, "down")
            candidates.append((head, end))

        kept = []
        for head, end in sorted(candidates, key=lambda pair: -pair[0].similarity):
            if any(max(abs(head.x_px - other.x_px), abs(head.y_px - other.y_px)) <= 16
                   for other in selected + [p[0] for p in kept]):
                continue
            kept.append((head, end))
        if kept:
            accepted.append((line, max(end for _, end in kept)))
            surfaces.append(dict(id=len(surfaces) + 1, points_px=line.points,
                                 clear_above_fraction=line.clear_above_fraction))
            selected.extend(head for head, _ in kept)
    return dict(surfaces=surfaces,
                candidates=[asdict(p) for p in sorted(selected, key=lambda p: (p.surface_id, p.x_px))])


def detect(image, templates=None):
    """Совместимость с прежним вызовом: только список найденных устьев."""
    return analyze(image, templates)['candidates']


def save_preview(image, result, directory, raster_index):
    """Обзор с контурами и отдельные крупные фрагменты найденных знаков."""
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"page-{result['page']:03d}-raster-{raster_index:02d}"
    preview = image.convert('RGB')
    preview.thumbnail((2200, 1600))
    scale_x, scale_y = preview.width / image.width, preview.height / image.height
    draw = ImageDraw.Draw(preview)
    font = ImageFont.load_default(size=17)
    for surface in result['surfaces']:
        points = [(round(x * scale_x), round(y * scale_y)) for x, y in surface['points_px']]
        draw.line(points, fill='#008b94', width=2)
    for i, head in enumerate(result['candidates'], 1):
        x, y = round(head['x_px'] * scale_x), round(head['y_px'] * scale_y)
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline='#d94801', width=2)
        draw.text((x + 9, y - 22), str(i), fill='#c93800', font=font, stroke_width=1, stroke_fill='white')
    preview_path = directory / f'{stem}.png'
    preview.save(preview_path)
    result['preview'] = str(preview_path)

    heads = result['candidates']
    if not heads:
        return
    columns = min(5, len(heads))
    montage = Image.new('RGB', (columns * 240, ((len(heads) + columns - 1) // columns) * 280), 'white')
    labels = ImageDraw.Draw(montage)
    for i, head in enumerate(heads):
        x, y = head['x_px'], head['y_px']
        crop = Image.new('RGB', (120, 120), 'white')
        box = (max(0, x - 60), max(0, y - 65), min(image.width, x + 60), min(image.height, y + 55))
        crop.paste(image.crop(box).convert('RGB'), (box[0] - x + 60, box[1] - y + 65))
        ImageDraw.Draw(crop).ellipse((56, 61, 64, 69), outline='#d94801', width=1)
        left, top = (i % columns) * 240, (i // columns) * 280
        montage.paste(crop.resize((240, 240), Image.Resampling.NEAREST), (left, top + 40))
        labels.text((left + 6, top + 4), f'{i+1}: ({x}, {y})', fill='black', font=font)
        labels.text((left + 6, top + 22), f"surface {head['surface_id']}, score {head['similarity']:.2f}",
                    fill='#555555', font=ImageFont.load_default(size=13))
    detail_path = directory / f'{stem}-details.png'
    montage.save(detail_path)
    result['detail_preview'] = str(detail_path)


def raster_result(image, page_number, image_name, templates, *, score_threshold=0.75,
                  preview_dir=None, raster_index=1):
    result = dict(page=page_number, raster=image_name, width_px=image.width,
                  height_px=image.height, **analyze(image, templates, score_threshold))
    if preview_dir is not None:
        save_preview(image, result, Path(preview_dir), raster_index)
    return result


def read_pdf(path, pages, skip_pages, templates, *, score_threshold=0.75, preview_dir=None):
    results = []
    with path.open('rb') as stream:
        pdf = PdfReader(stream)
        selected = pages or range(1, len(pdf.pages) + 1)
        for number in dict.fromkeys(selected):
            if not 1 <= number <= len(pdf.pages):
                raise ValueError(f'Номер страницы {number} за пределами 1–{len(pdf.pages)}')
            if number in skip_pages:
                continue
            page = pdf.pages[number - 1]
            resources = page['/Resources'] if '/Resources' in page else {}
            xobjects = resources['/XObject'] if '/XObject' in resources else {}
            keys = page.images.keys()
            if not keys:
                print(f'Страница {number}: нет встроенного растра; векторную страницу нужно растрировать', file=sys.stderr)
            for index, key in enumerate(keys, 1):
                # Не пережимаем исходный JPEG и не меняем его разрешение.
                obj = xobjects[key] if isinstance(key, str) and key in xobjects else None
                filters = obj.get('/Filter', []) if obj is not None else []
                if '/DCTDecode' in filters:
                    raster = Image.open(BytesIO(obj.get_data()))
                    name = str(key)
                else:
                    image_file = page.images[key]
                    raster, name = image_file.image, image_file.name
                with raster:
                    result = raster_result(raster, number, name, templates,
                                           score_threshold=score_threshold,
                                           preview_dir=preview_dir, raster_index=index)
                    results.append(result)
                    print(f"Страница {number}, растр {index}: поверхностей {len(result['surfaces'])}, "
                          f"устьев {len(result['candidates'])}", file=sys.stderr)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Исходный PDF или изображение (PNG, JPEG, TIFF)')
    parser.add_argument('--pages', type=int, nargs='+', help='Страницы PDF, начиная с 1')
    parser.add_argument('--skip-pages', type=int, nargs='+', default=[], help='Например, страница легенды')
    parser.add_argument('--output', type=Path, help='Записать JSON в файл вместо стандартного вывода')
    parser.add_argument('--preview-dir', type=Path, help='Каталог обзоров и крупных фрагментов устьев')
    parser.add_argument('--score-threshold', type=float, default=0.75, help='Порог сходства треугольника (0–1, по умолчанию 0.75)')
    args = parser.parse_args()
    if not 0 < args.score_threshold <= 1:
        parser.error('--score-threshold должен быть больше 0 и не больше 1')
    templates = triangle_templates()
    if args.source.suffix.lower() == '.pdf':
        results = read_pdf(args.source, args.pages, args.skip_pages, templates,
                           score_threshold=args.score_threshold, preview_dir=args.preview_dir)
    else:
        if args.pages or args.skip_pages:
            parser.error('Параметры выбора страниц относятся к PDF')
        with Image.open(args.source) as image:
            results = [raster_result(image, 1, args.source.name, templates,
                                     score_threshold=args.score_threshold, preview_dir=args.preview_dir)]
    payload = json.dumps(dict(source=args.source.name, method='surface_then_triangle_and_shaft',
                              coordinate_system='source_raster_pixels_top_left', rasters=results),
                         indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + '\n', encoding='utf-8')
    else:
        print(payload)


if __name__ == '__main__':
    main()
