# FastPlate CER calibration

Each scene/source uses its official transcription and all its available LR frames. The scorer applies the network's 72 × 32 bicubic canvas with replicated borders, then runs four FastPlate recognizers separately (CCT-S v1, CCT-S v2, CCT-XS v2 and European MobileViT v2). Each read contributes its Levenshtein edit distance divided by the reference text length. The scene score averages those reads across models and frames, with equal scene weights in the reported distributions.

## Calibrate a synthesis profile

`prepare_synth_cer.py` renders one profile alongside the five real LR frames of each track. Use `--tracks diagnostic` for the 256 + 256 training tracks marked `prior_diagnostic`. Use `--tracks holdout` to replay the 512 paths in their original order from `calibration/v5-holdout/inputs/frames.csv` (seed 46). The exporter reads plate labels from `splits/v1/lrlpr.csv` and requires 256 distinct training plates per scenario, unique across both scenarios. A missing track or a shared plate with diagnostics, pilots, validation or official test stops the holdout export and preserves the selection. [Frozen holdout](lrlpr-holdout-v1.txt)

`image_stats.py` measures brightness, contrast, gradient energy, Laplacian variance and inter-frame variation per source. [Profile v5 results](../../docs/lrlpr-synthesis.md)

```bash
study=~/datasets/RESTORE_LRLPR26
mkdir -p "$study/calibration"
for tracks in diagnostic holdout; do
  run_dir=$(mktemp -d "$study/calibration/v5-$tracks-XXXXXX")
  uv run python tools/calibration/prepare_synth_cer.py --dataset ~/datasets/LRLPR-26 --study "$study" \
      --profiles configs/synthesis/lrlpr-v5.yaml --source v5 --tracks "$tracks" --output "$run_dir/inputs"
  uv run python tools/calibration/ocr_all.py --manifest "$run_dir/inputs/frames.csv" --output "$run_dir/scores"
  uv run python tools/calibration/image_stats.py --manifest "$run_dir/inputs/frames.csv" --output "$run_dir/stats"
  uv run --with matplotlib --with scipy python tools/calibration/summarize_cer.py \
      --per-scene "$run_dir/scores/per_scene.csv" --output "$run_dir/report"
done
```

`summarize_cer.py` accepts any set of sources as long as every track has a score for each of them and for `real`.

## Reproduce the pilot comparison

From the training repository root, use its Python environment with the ensemble dependencies and four FastPlate checkpoints. The preparation step reads the LRLPR split and saved pilot profiles, and imports the challenge n_RCD generator (revision `1a80df505e0e9488761d2c689a4ebdc4fb86f8a3`) and the pilot v3 module. The figure uses Matplotlib and SciPy. Use a new run directory for each independent measurement.

```bash
study=~/datasets/RESTORE_LRLPR26
challenge=~/sr-forge-jsadel
run_dir="$study/calibration/cer-512"

PYTHONPATH="$challenge:$study/pilot/v3" uv run python tools/calibration/prepare_lrlpr_cer.py \
    --dataset ~/datasets/LRLPR-26 --study "$study" \
    --base-config "$challenge/xlpsr_challenge/n_RCD/configs/ufpr-synthburst-v2-final-rams9.yaml" \
    --output "$run_dir/inputs"

uv run python tools/calibration/ocr_all.py --manifest "$run_dir/inputs/frames.csv" \
    --models checkpoints/fastplate --output "$run_dir/scores" --device cuda
uv run --with matplotlib --with scipy python tools/calibration/summarize_cer.py \
    --per-scene "$run_dir/scores/per_scene.csv" --output "$run_dir/report"
```

The preparation step takes all 512 training rows marked `prior_diagnostic=True`. Each selected track contributes five real LR frames. Each synthetic profile generates nine LR frames from HR3 at the native LR3 size, using seed 123 plus the numeric track ID. The v3 profile uses v2 as its baseline. In scenario B its extra blur depends on the gradients of the paired real LR3 and synthetic reference.

For a different evaluation set, supply a frame CSV directly to the scorer. Its columns are `scenario,scene,plate_text,source,frame`. Each row identifies one image. Paths may be absolute or relative to the manifest. The scorer accepts arbitrary source names, including cropped challenge images. Predictions and edit counts are in `scores/per_frame.csv`. CER and the fraction of exact reads are in `scores/per_scene.csv`.

The summary checks that every track has a score for every source. It writes the empirical cumulative distributions to `report/cer_ecdf.png` and the summary to `report/summary.csv`. The one-dimensional Wasserstein distance measures the separation of the full scene-CER distributions. Paired mean absolute error and Spearman correlation compare scores on the same tracks. The easy-scene fraction uses the strict threshold CER < 0.20.

## Diagnostic result

There were 256 scenes per scenario. A contained 252 unique plate texts and B contained 256. Each of the 16,384 frames contributed four predictions (65,536 reads overall).

| Scenario | Profile | Median CER | Middle 50% | Scenes with CER < 0.20 | Wasserstein distance to real |
| --- | --- | ---: | ---: | ---: | ---: |
| A | Real LR | 0.768 | 0.627–0.864 | 0 | 0 |
| A | v1 | 0.857 | 0.712–0.922 | 3 | 0.071 |
| A | v2 | 0.365 | 0.151–0.648 | 86 | 0.326 |
| A | v3 | 0.359 | 0.151–0.624 | 86 | 0.340 |
| B | Real LR | 0.843 | 0.771–0.900 | 0 | 0 |
| B | v1 | 0.905 | 0.794–0.948 | 3 | 0.057 |
| B | v2 | 0.482 | 0.233–0.811 | 48 | 0.299 |
| B | v3 | 0.544 | 0.298–0.837 | 40 | 0.267 |

v1 was the closest starting point in both scenarios and its median CER exceeded that of real LR in both. In B its scene-level rank correlation with real LR was only 0.063. These are calibration results on the fixed training diagnostic subset. Applying the tuned profile to fresh tracks and comparing downstream SR training are separate evaluations.
