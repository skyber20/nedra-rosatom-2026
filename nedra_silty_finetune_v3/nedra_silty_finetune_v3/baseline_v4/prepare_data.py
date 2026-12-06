"""Prepare native mask-aware training, calibration and held-out diagnostic windows."""
import argparse,csv,hashlib,json
from pathlib import Path
from windows import region_windows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parent
    records=json.loads((root/"regions.json").read_text(encoding="utf-8"))
    rows=[]
    for spec in records:
        for i,(patch,coords) in enumerate(region_windows(root,spec)):
            file=Path(spec["split"])/spec["class_id"]/f'{spec["id"]}_{i:03}.png'
            dest=args.output/file
            dest.parent.mkdir(parents=True,exist_ok=True)
            patch.save(dest)
            rows.append(dict(file=file.as_posix(),region=spec["id"],class_id=spec["class_id"],
              group=spec["group"],split=spec["split"],source_page=spec["source_page"],
              bbox=json.dumps(coords),sha256=hashlib.sha256(patch.tobytes()).hexdigest()))
    seen={}
    for row in rows:
        key=row["sha256"]
        if seen.setdefault(key,row["split"])!=row["split"]:
            raise ValueError("Identical image in different subsets")
    with (args.output/"manifest.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    summary={}
    for spec in records:
        subset=[r for r in rows if r["region"]==spec["id"]]
        summary[spec["id"]]=dict(class_id=spec["class_id"],split=spec["split"],windows=len(subset))
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
