"""Generate reproducible synthetic vertical wells and an interactive 3D plot.

Only the lithology dictionary comes from the source legend. Coordinates,
elevations, groundwater levels and lithology sequences are artificial.
The generator uses the Python standard library and never interpolates wells.
"""

import argparse
import colorsys
import json
import math
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


class LithologyBag:
    """Shuffled cycles cover the dictionary without adjacent duplicates."""

    def __init__(self, items, rng):
        self.items = items
        self.rng = rng
        self.remaining = []
        self.previous = None

    def take(self):
        if not self.remaining:
            self.remaining = list(self.items)
            self.rng.shuffle(self.remaining)
            if len(self.remaining) > 1 and self.remaining[-1] == self.previous:
                self.remaining[0], self.remaining[-1] = self.remaining[-1], self.remaining[0]
        self.previous = self.remaining.pop()
        return self.previous


def validate(dataset):
    """Reject invalid elevations, empty intervals and broken well references."""
    rocks = {rock["id"] for rock in dataset["legend"]["lithologies"]}
    seen_wells, seen_intervals, positions = set(), set(), set()
    for well in dataset["wells"]:
        assert well["id"] not in seen_wells, "Duplicate well ID"
        seen_wells.add(well["id"])
        position = (well["x_m"], well["y_m"])
        assert position not in positions, "Overlapping well coordinates"
        positions.add(position)
        assert well["synthetic"] is True
        assert all(math.isfinite(well[k]) for k in ("x_m", "y_m", "collar_z_m", "total_depth_m"))
        assert 0 < well["groundwater_depth_m"] < well["total_depth_m"]
        assert math.isclose(well["collar_z_m"] - well["groundwater_depth_m"], well["groundwater_z_m"], abs_tol=1e-7)
        assert 1 <= len(well["intervals"]) <= 18
        previous_depth, previous_z = 0.0, well["collar_z_m"]
        for order, interval in enumerate(well["intervals"], 1):
            assert interval["id"] not in seen_intervals
            seen_intervals.add(interval["id"])
            assert interval["order"] == order
            assert interval["lithology_id"] in rocks
            assert interval["depth_top_m"] == previous_depth, "Gap or overlap"
            assert interval["z_top_m"] == previous_z, "Elevation gap or overlap"
            assert interval["depth_bottom_m"] > interval["depth_top_m"]
            assert interval["z_top_m"] > interval["z_bottom_m"]
            for suffix in ("top", "bottom"):
                expected = well["collar_z_m"] - interval[f"depth_{suffix}_m"]
                assert math.isclose(expected, interval[f"z_{suffix}_m"], abs_tol=1e-7)
            previous_depth = interval["depth_bottom_m"]
            previous_z = interval["z_bottom_m"]
        assert previous_depth == well["total_depth_m"]
    return {"wells": len(seen_wells), "intervals": len(seen_intervals),
            "lithologies_used": len({i["lithology_id"] for w in dataset["wells"] for i in w["intervals"]})}


def generate(count=24, seed=20261204):
    if not 1 <= count <= 500:
        raise ValueError("Количество скважин должно быть от 1 до 500")
    rng = random.Random(seed)
    legend = json.loads((ROOT / "legend.json").read_text(encoding="utf-8"))
    for index, rock in enumerate(legend["lithologies"]):
        rgb = colorsys.hls_to_rgb((index * 0.61803398875) % 1, .47 + .05 * (index % 3), .57)
        rock["color"] = "#" + "".join(f"{round(v * 255):02x}" for v in rgb)
    bags = {group: LithologyBag([r["id"] for r in legend["lithologies"] if r["group"] == group], rng)
            for group in legend["groups"]}
    columns = math.ceil(math.sqrt(count * 1.5))
    wells = []
    for index in range(count):
        well_id = f"SYN-{index + 1:03d}"
        x = round(30 + (index % columns) * 75 + rng.uniform(-8, 8), 2)
        y = round(30 + (index // columns) * 75 + rng.uniform(-8, 8), 2)
        collar = round(1140 + .045 * x + .025 * y + rng.uniform(-4, 4), 2)
        codes = [bags["cover"].take() for _ in range(rng.randint(5, 12))]
        codes += [bags["weathering"].take()]
        codes += [bags["basement"].take() for _ in range(rng.randint(1, 3))]
        depth_cm = rng.randint(7000, 15000)
        # Integer centimetres guarantee continuous, positive, exactly summable intervals.
        weights = [rng.gammavariate(1.4, 1) for _ in codes]
        remaining = depth_cm - 50 * len(codes)
        thicknesses = [50 + int(remaining * weight / sum(weights)) for weight in weights]
        thicknesses[-1] += depth_cm - sum(thicknesses)
        intervals, top_cm = [], 0
        collar_cm = round(collar * 100)
        for order, (code, thickness) in enumerate(zip(codes, thicknesses), 1):
            bottom_cm = top_cm + thickness
            intervals.append({
                "id": f"{well_id}-L{order:02d}", "order": order, "lithology_id": code,
                "depth_top_m": top_cm / 100, "depth_bottom_m": bottom_cm / 100,
                "z_top_m": (collar_cm - top_cm) / 100,
                "z_bottom_m": (collar_cm - bottom_cm) / 100,
            })
            top_cm = bottom_cm
        water_cm = rng.randint(800, min(3000, depth_cm // 2))
        wells.append({
            "id": well_id, "synthetic": True, "trajectory": "vertical",
            "x_m": x, "y_m": y, "collar_z_m": collar, "total_depth_m": depth_cm / 100,
            "groundwater_depth_m": water_cm / 100,
            "groundwater_z_m": (collar_cm - water_cm) / 100,
            "intervals": intervals,
        })
    dataset = {
        "schema_version": "1.0", "synthetic": True,
        "purpose": "Тестирование импорта и 3D-визуализации отдельных скважин",
        "coordinate_system": {"type": "local_cartesian", "units": "m", "crs": None,
                              "vertical_datum": "synthetic", "z_positive": "up"},
        "generation": {"seed": seed, "count": count, "algorithm": "shuffled-lithology-bags-v1",
                       "assumptions": ["Все скважины вертикальные", "X/Y и высотные отметки условные",
                                       "Последовательности пород тестовые и не являются геологическим прогнозом",
                                       "Породы между скважинами не моделируются",
                                       "Порядковый номер интервала действует только внутри своей скважины"]},
        "display": {"well_radius_m": 4, "radius_is_exaggerated": True, "vertical_scale": 1.5},
        "legend": legend, "wells": wells,
    }
    validate(dataset)
    return dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs" / "synthetic-wells")
    parser.add_argument("--plotly-js", type=Path, help="Локальный plotly.js для автономного HTML")
    args = parser.parse_args()
    dataset = generate(args.count, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    data_path = args.output / "synthetic_wells.json"
    data_path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Round-trip the saved data, independently of the in-memory serialization.
    summary = validate(json.loads(data_path.read_text(encoding="utf-8")))
    template = (ROOT / "viewer.html").read_text(encoding="utf-8")
    local_bundle = args.plotly_js or args.output / "plotly-3.3.0.min.js"
    if local_bundle.is_file():
        bundle = local_bundle.read_text(encoding="utf-8")
        if "plotly.js v3.3.0" not in bundle[:500] or len(bundle) < 4_000_000:
            raise ValueError("Ожидался полностью загруженный Plotly 3.3.0")
        plotly = "<script>" + bundle.replace("</script", "<\\/script") + "</script>"
        offline = True
    else:
        plotly = '<script src="https://cdn.plot.ly/plotly-3.3.0.min.js"></script>'
        offline = False
    inline_data = json.dumps(dataset, ensure_ascii=False).replace("<", "\\u003c")
    html = template.replace("<!-- PLOTLY_BUNDLE -->", plotly).replace("/* DATASET_JSON */ null", inline_data)
    html = html.replace("<!-- CONNECTION_MODE -->", "Автономный просмотр" if offline else "Для загрузки Plotly нужен интернет")
    (args.output / "wells_3d.html").write_text(html, encoding="utf-8")
    web_html = template.replace("<!-- PLOTLY_BUNDLE -->", '<script src="https://cdn.plot.ly/plotly-3.3.0.min.js"></script>')
    web_html = web_html.replace("/* DATASET_JSON */ null", inline_data)
    web_html = web_html.replace("<!-- CONNECTION_MODE -->", "Для загрузки Plotly нужен интернет")
    (args.output / "wells_3d_web.html").write_text(web_html, encoding="utf-8")
    print(json.dumps({**summary, "offline": offline, "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
