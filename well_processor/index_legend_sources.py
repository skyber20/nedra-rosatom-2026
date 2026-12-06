"""Rebuild the mapping from each original embedded raster to its source folder."""

import argparse
from hashlib import sha256
from pathlib import Path

from pypdf import PdfReader

from .legend_reference import DEFAULT_CATALOG, SOURCE_FOLDERS
from .records import sha256 as file_hash, write_json


def build(documents):
    seen = set()
    members = {}
    for path in documents:
        family = SOURCE_FOLDERS[file_hash(path)]
        seen.add(family)
        for page in PdfReader(path).pages:
            resources = page.get("/Resources")
            objects = resources.get_object().get("/XObject") if resources else None
            for ref in objects.get_object().values() if objects else ():
                obj = ref.get_object()
                if (obj.get("/Subtype") == "/Image" and "/DCTDecode" in obj.get("/Filter", [])
                        and min(obj["/Width"], obj["/Height"]) >= 600):
                    members.setdefault(sha256(obj.get_data()).hexdigest(), set()).add(family)
    if seen != set(SOURCE_FOLDERS.values()):
        raise ValueError("Для индекса нужны все зарегистрированные исходные PDF")
    return {key: next(iter(values)) for key, values in sorted(members.items()) if len(values) == 1}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("documents", type=Path, nargs="+")
    args = parser.parse_args()
    write_json(DEFAULT_CATALOG.with_name("source-rasters.json"), build(args.documents))
