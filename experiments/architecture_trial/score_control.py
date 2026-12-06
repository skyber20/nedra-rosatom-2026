"""Per-slot metrics on the supplied control, measured independently from the calculation code."""

import argparse
import json
from math import sqrt
from openpyxl import load_workbook


def score(pred, truth):
    def read(path):
        ws = load_workbook(path, data_only=True, read_only=True).worksheets[0]
        return {
            str(row[0]): row
            for row in ws.values
            if row[0] is not None and row[0] != "Номер скважины"
        }

    got, gold = read(pred), read(truth)
    amounts = []
    tops = []
    waters = []
    layers = names = found = 0
    absdiff = []
    for key, g in gold.items():
        p = got.get(key, ())
        if p and p[1] is not None:
            tops.append(abs(p[1] - g[1]))
        if p and p[2] is not None and g[2] is not None:
            waters.append(abs(p[2] - g[2]))
        for c in range(3, 39, 2):
            if g[c + 1] is None:
                continue
            layers += 1
            if not p:
                continue
            if p[c + 1] is not None:
                found += 1
                names += int(p[c + 1] == g[c + 1])
            if g[c] is not None and p[c] is not None:
                absdiff.append(abs(p[c] - g[c]))
                amounts.append((p[c] - g[c]) ** 2)
    return dict(
        gold_wells=len(gold),
        found_ids=len(set(gold) & set(got)),
        missed_ids=sorted(set(gold) - set(got)),
        extra_ids=sorted(set(got) - set(gold)),
        gold_named_slots=layers,
        pred_names_on_those_slots=found,
        exact_names=names,
        matched_numeric_slots=len(amounts),
        mae_m=sum(absdiff) / len(absdiff) if absdiff else None,
        rmse_m=sqrt(sum(amounts) / len(amounts)) if amounts else None,
        collars_read=len(tops),
        collars_exact=sum(v < 1e-6 for v in tops),
        water_read=len(waters),
        water_exact=sum(v < 0.05 for v in waters),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pred")
    p.add_argument("truth")
    a = p.parse_args()
    print(json.dumps(score(a.pred, a.truth), ensure_ascii=False, indent=2))
