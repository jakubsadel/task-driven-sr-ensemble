# LRLPR-26 synthetic bursts (profile v5)

Synthetic LRLPR scenes reuse a training HR frame (HR3) and render nine LR frames at the native size of the paired real LR3. We calibrated v5 against real LR separately for scenarios A and B using FastPlate CER and image statistics. [Profile parameters](../configs/synthesis/lrlpr-v5.yaml) · [Burst generator](../task_driven_sr/synthesis/burst.py)

## Training export

From the repository root, use the v1 split and a new output directory.

```bash
study=~/datasets/RESTORE_LRLPR26
uv run python tools/export_lrlpr_synth.py --dataset ~/datasets/LRLPR-26 \
    --split "$study/splits/v1/lrlpr.csv" --profiles configs/synthesis/lrlpr-v5.yaml \
    --output "$study/synth/v5"
```

The full v5 export covers 9,000 training scenes in A and 8,999 in B. Each scene directory contains a byte-for-byte copy of its source HR3 and nine RGB PNGs, with `lr-005.png` as the reference. Each `manifest.jsonl` row gives the relative scene path, official label, scenario, layout, HR and LR filenames, native LR dimensions and seed (123 plus the numeric track ID). The export also includes the profile YAML and the split and profile checksums.

### Ukrainian plates

The Ukrainian source provides 193 × 72 HR crops and YOLO character boxes. The offline export assigns one profile to each of the 8,000 eligible training scenes, 4,000 per profile, using seed 42. Each scene draws a native LR width from the training LR3 widths of its assigned LRLPR scenario. Rounding `width × 72 / 193` gives the LR height. The 12 previewed plates retain the width and burst seed shown in the pilot for their assigned profile. Each scene keeps its original HR, character annotations and nine synthetic frames, with LR5 as the reference.

```bash
study=~/datasets/RESTORE_LRLPR26
uv run python tools/export_ukr_synth.py --dataset ~/datasets/synth_ukr_dataset \
    --study "$study" --pilot "$study/pilot/ukr-v5-ab/manifest.csv" --output "$study/synth/ukr-v5"
```

## Degradation chain

Each frame passes through the same fixed steps:

1. Warp around the plate centre. The middle frame is the unshifted reference. Each other frame gets an independent shift and scale change within ranges drawn once per scene.
2. Area downsampling to a fraction of the native LR grid (`effective_resolution`, 0.5–0.7), then bicubic upsampling to the native size.
3. Unsharp masking.
4. Gain and contrast.
5. JPEG compression on the LR grid with a random 8 × 8 block offset. Scenario B is re-saved at quality 90, matching the distributed files.

## Why this chain

On each diagnostic track we resized HR3 once to the paired LR3 dimensions with OpenCV `INTER_AREA`, then scored that single image on the 72 × 32 canvas. Averaging the four OCR reads per track gave a median CER of 0.0714 in A and 0.0357 in B. On the same tracks, averaging reads over the five real LR frames gave 0.768 and 0.843. Reducing HR3 to the native LR dimensions alone leaves the characters much easier to read.

- **Gaussian blur.** The `blur0.9` control gave median CER of 0.41 in A and 0.59 in B while reducing median gradient energy to 0.24× and 0.32× real, respectively. For pilots v1–v3 the gradient-energy ratios ranged from 0.41× to 0.64×.
- **Strong JPEG (quality ≈ 10).** The CER distribution is close to real (W1 of 0.014 in A and 0.028 in B). The frames show block and ringing patterns. Median Laplacian variance reaches 1.78× real in B, where the frames also undergo a second JPEG save.
- **Profile v5.** A resolution loss below the pixel grid, followed by sharpening and compression, brings the CER distributions and the medians of all four spatial image statistics close to real. Visually, characters often merge into blobs while the plate border stays sharp, as in the camera frames.

## Calibration protocol

The calibration used the 256 + 256 training tracks marked `prior_diagnostic` in the split manifest. The holdout contains another 256 training tracks per scenario, one per plate. Its track IDs and order are frozen from the original seed-46 run. Each holdout export checks the current split and pilot manifests for plate overlap with the diagnostic cohort, pilots, validation and official test. [Frozen track list](../tools/calibration/lrlpr-holdout-v1.txt) · [Calibration commands](../tools/calibration/README.md)

- **Recognisability.** The scene CER is the mean of four FastPlate models over all frames (5 real, 9 synthetic) on the network's 72 × 32 canvas. Distributions are compared by the 1D Wasserstein distance (W1), quartiles and the number of easy scenes (CER < 0.20).
- **Image statistics.** Brightness, contrast, gradient energy and Laplacian variance are measured on the native middle frame. Inter-frame variation is the mean absolute luminance difference from the middle frame on the canvas.

## Results

Median scene CER, with the middle 50% of scenes in brackets:

| Tracks | Scenario | Real LR | v5 | W1 | Easy scenes, real / v5 | Paired Spearman |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Diagnostic | A | 0.768 [0.627–0.864] | 0.766 [0.627–0.861] | 0.027 | 0 / 4 | 0.63 |
| Diagnostic | B | 0.843 [0.771–0.900] | 0.821 [0.740–0.889] | 0.021 | 0 / 0 | 0.47 |
| Holdout | A | 0.807 [0.684–0.886] | 0.813 [0.693–0.877] | 0.013 | 1 / 1 | 0.64 |
| Holdout | B | 0.836 [0.750–0.900] | 0.821 [0.741–0.874] | 0.019 | 0 / 0 | 0.50 |

On the diagnostic tracks, the earlier pilots reach W1 of 0.071 / 0.057 (v1), 0.326 / 0.299 (v2) and 0.340 / 0.267 (v3) for A / B.

The four spatial columns give the ratio of the synthetic median to the real median. The final column gives the absolute luminance differences on a 0–1 scale.

| Tracks | Source | Brightness | Contrast | Gradient energy | Laplacian variance | Inter-frame variation, median (real) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Diagnostic A | v5 | 1.02 | 0.91 | 1.00 | 0.93 | 0.120 (0.118) |
| Diagnostic B | v5 | 1.01 | 1.01 | 1.05 | 1.00 | 0.118 (0.105) |
| Holdout A | v5 | 1.07 | 0.92 | 1.02 | 0.88 | 0.117 (0.118) |
| Holdout B | v5 | 1.03 | 0.98 | 1.12 | 1.14 | 0.125 (0.105) |
| Diagnostic A | v1 | 1.04 | 0.72 | 0.45 | 0.57 | 0.059 (0.118) |
| Diagnostic B | v1 | 1.01 | 0.85 | 0.41 | 0.62 | 0.041 (0.105) |

### Frame-to-frame changes in scenario B

On the 256 holdout tracks in B, the median luminance difference from the middle frame was 0.1054 for real LR and 0.1252 for v5 (+19%). At the 10th percentile the values were 0.0473 and 0.0786, so the quiet end of the synthetic distribution also showed larger changes. Shuffling the non-reference frames leaves this statistic unchanged.

To measure changes in sequence order, we compared real LR1–LR5 with synthetic LR3–LR7. For each source we averaged the absolute pixelwise luminance differences over four consecutive frame pairs on the same 72 × 32 canvas. The median across tracks was 0.1053 for real and 0.1393 for v5 (+32%). Adjacent synthetic frames therefore change more in brightness and appearance. This measurement combines displacement with changes in sharpening, gain, contrast and compression. It cannot isolate physical motion or establish that v5 reproduces camera trajectories.

## Limitations

- CER from a frozen OCR is a proxy. Whether v5 helps SR training has to be measured by comparing real and real + synthetic Stage 2 runs.
- All nine synthetic frames have the LR3 size. Real crops change size within a scene (median spread 9% in A, 6% in B). The profile models this only through content scale jitter.
- Synthetic frames come from HR3, so they share its viewpoint. Real LR frames are separate captures.
- Ukrainian LR sizes come from LRLPR width distributions. The lack of paired real Ukrainian LR limits direct calibration on this source.
