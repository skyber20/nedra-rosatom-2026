"""Compare three checkpoints on identical mask-aware windows and preserve per-region refusals."""
import argparse,csv,json
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image
import torch

from lithology.selective import LayerClassifier,classify_patches
from lithology.evidence import predict_with_features
from lithology.preprocessing import normalize_patch

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_package",type=Path)
    parser.add_argument("previous_model",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    models={
        "v2":LayerClassifier(root=args.baseline_package/"model"),
        "v3":LayerClassifier(root=args.previous_model),
        "v4":LayerClassifier(root=ROOT/"model"),
    }
    manifest=list(csv.DictReader((ROOT/"data_final/manifest.csv").open(encoding="utf-8-sig")))
    specs=json.loads((ROOT/"regions.json").read_text(encoding="utf-8"))
    results=[]
    for spec in specs:
        rows=[r for r in manifest if r["region"]==spec["id"]]
        images=[]
        for row in rows:
            with Image.open(ROOT/"data_final"/row["file"]) as image:
                images.append(image.convert("RGB").copy())
        boxes=[json.loads(r["bbox"]) for r in rows]
        for name,api in models.items():
            result=classify_patches(api.model,images,boxes,api.classes,policy=api.policy,reference_bank=api.bank)
            if images:
                probabilities,_=predict_with_features(api.model,images)
                labels=[api.model.names[i] for i in probabilities.argmax(1)]
            else:
                labels=[]
            results.append(dict(region=spec["id"],target=spec["class_id"],split=spec["split"],
                model=name,windows=len(rows),window_correct=sum(t==spec["class_id"] for t in labels),
                window_predictions=dict(Counter(labels)),result=result))
        print(spec["id"],[(r["model"],(r["result"]["candidate"] or {}).get("class_id"),
           (r["result"]["prediction"] or {}).get("class_id")) for r in results[-3:]],flush=True)
    (args.output/"regions.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    fields=["region","split","target","model","windows","window_correct","candidate","prediction","reasons"]
    table=[]
    for row in results:
        r=row["result"]
        table.append({**{k:row[k] for k in fields[:6]},
          "candidate":(r["candidate"] or {}).get("class_id"),
          "prediction":(r["prediction"] or {}).get("class_id"),"reasons":",".join(r["review_reasons"])})
    with (args.output/"regions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(table)
    old=json.loads((args.baseline_package/"evaluation/v2_rectangle_diagnostic.json").read_text())["records"]
    controls={}
    for variant,field in [("before","before_image"),("expanded","default_rectangle")]:
        images=[]
        for row in old:
            rel=row[field]["image"] if variant=="expanded" else row[field]
            with Image.open(args.baseline_package/"evaluation"/rel) as image:
                images.append(normalize_patch(image))
        columns={}
        for name,api in models.items():
            probs,_=predict_with_features(api.model,images)
            columns[name]=[api.model.names[i] for i in probs.argmax(1)]
        rows=[]
        for i,row in enumerate(old):
            rows.append(dict(id=row["id"],target=row["target"],**{k:v[i] for k,v in columns.items()}))
        controls[variant]=dict(total=len(rows),correct={name:sum(r[name]==r["target"] for r in rows)
            for name in models},regressions_v4=sum(r["v3"]==r["target"] and r["v4"]!=r["target"] for r in rows),
            fixes_v4=sum(r["v3"]!=r["target"] and r["v4"]==r["target"] for r in rows))
        (args.output/f"old_{variant}.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    summary=dict(controls=controls,regions={})
    for split in ("val","test","regression"):
        summary["regions"][split]={}
        for name in models:
            selected=[r for r in results if r["split"]==split and r["model"]==name]
            summary["regions"][split][name]=dict(total=len(selected),
                correct_candidates=sum((r["result"]["candidate"] or {}).get("class_id")==r["target"] for r in selected),
                accepted=sum(r["result"]["prediction"] is not None for r in selected),
                correct_accepted=sum((r["result"]["prediction"] or {}).get("class_id")==r["target"] for r in selected),
                false_weather_accepted=sum((r["result"]["prediction"] or {}).get("class_id")=="weathered_basement"
                  and r["target"]!="weathered_basement" for r in selected))
    (args.output/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
