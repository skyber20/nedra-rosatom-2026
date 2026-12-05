# One layer and one legend on the Responses API

The client sends a native layer crop and a single cached legend montage to the configured Selectel Token Factory endpoint. Pydantic builds the strict JSON Schema from that legend's actual IDs. A successful response contains one ID and visual evidence. The ID-to-name lookup and scoring happen locally.

Run from the worktree root with the project's Python environment and `PYTHONPATH=src`. The saved experiment is in `runs/lithology-vlm-pairs/responses-montage-01/`. Its images, visual labels, source coordinates, responses and report are local git-ignored artifacts.

## Read the completed experiment offline

```sh
run_dir=runs/lithology-vlm-pairs/responses-montage-01
python -m json.tool "$run_dir/metrics.json"
PYTHONPATH=src python -c 'from pathlib import Path; from benchmarks.lithology_vlm_pairs.responses.evaluate import evaluate; import sys; print(evaluate(Path(sys.argv[1]))["all"])' "$run_dir"
```

## Reproduce the stages

The commands below show the original order of operations. The two commands with an environment file use the network. The request ledgers prevent replaying a completed series in place. The preparation command takes the registered native rectangles, their visual reference and an approved montage from the previous experiment. Each native crop must match the hash recorded during visual review.

```sh
export PYTHONPATH=src
pkg=benchmarks.lithology_vlm_pairs.responses
samples=runs/lithology-vlm-pairs
run_dir="$samples/responses-montage-01"
env_file="$(git rev-parse --path-format=absolute --git-common-dir)/../.env"
python -m "$pkg.probe" --dir "$run_dir" --env-file "$env_file"
python -m "$pkg.prepare" "$run_dir" "$run_dir/review/gold.json" \
  "$samples/full-legend-01/ground-truth.json" "$samples/legend-montage-01"
python -m "$pkg.run" --dir "$run_dir" --env-file "$env_file"
python -m "$pkg.evaluate" "$run_dir"
```

The synthetic probe uses two generated geometric images. The working series checks the acknowledged model, schema and reasoning effort against the probe and sends each registered pair once. The result distinguishes invalid ID, invalid output, refusal, incomplete response, provider error and a schema-valid choice. A mixed visual reference can be scored for a predeclared base class. An indeterminate visual reference stays outside both accuracy denominators. All registered cases remain in the coverage counts.
