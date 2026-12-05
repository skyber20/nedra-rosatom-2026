"""Draw without replacement from difficulty strata established before inference."""

import argparse
import csv
import json
from pathlib import Path
import random
import secrets


def select(seed):
    with Path(__file__).with_name("pool.csv").open() as stream:
        pool = [row for row in csv.DictReader(stream) if row["excluded"] == "0"]
    rng = random.Random(seed)
    while True:
        rows = [
            r
            for level, count in enumerate([1, 2, 6, 6], 1)
            for r in rng.sample([p for p in pool if int(p["difficulty"]) == level], count)
        ]
        if (
            len({r["folder"] for r in rows}) == 3
            and len({(r["folder"], r["page"]) for r in rows}) == 15
        ):
            break
    return {
        "seed": seed,
        "cases": [dict(r, id=f"F{r['folder']}_p{int(r['page']):02}_img{r['obj']}") for r in rows],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    result = select(args.seed if args.seed is not None else secrets.randbits(48))
    with args.output.open("x") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
